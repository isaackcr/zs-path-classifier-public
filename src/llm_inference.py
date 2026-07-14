import argparse
import os
import platform
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
import pandas as pd
import yaml

from json_response_parser import (
    parse_response_source,
    reasoning_response_has_trace_marker,
    reasoning_text_from_response,
    reasoning_word_count_from_response,
)

RUN_START_PERF = time.perf_counter()
RUN_START_DT = datetime.now(UTC)


_LOG_LOCK = threading.Lock()

# Excel caps a single cell at 32,767 characters. A longer quoted field — and these
# free-text columns carry embedded newlines — makes Excel mis-parse where the field
# ends and spill its tail across later rows, corrupting the sheet. Cap these columns at
# the limit in the CSV (with a pointer) and write the full text to a per-row sidecar.
#
# Excel counts each embedded line break as a CR+LF pair (two characters) against that
# limit, even though we store each as a single "\n". A cell trimmed to exactly 32,767
# raw chars therefore still overflows once Excel re-counts its newlines, and the tail
# spills into the next row. Budget by that Excel-counted length (newlines cost 2) and
# keep a small margin below the hard limit.
EXCEL_CELL_LIMIT = 32767
EXCEL_CELL_SAFETY_MARGIN = 16
EXCEL_OVERFLOW_FIELDS = ("llm_response", "reasoning_trace", "parse_errors")


def excel_cell_length(text: str) -> int:
    """Characters Excel attributes to a cell: each newline counts as CR+LF (2 chars)."""
    return len(text) + text.count("\n")


class RecoverableGenerationError(Exception):
    pass


def log(message: str) -> None:
    with _LOG_LOCK:
        print(f"[llm_inference] {message}", file=sys.stderr, flush=True)


def flush_pending_rows(
    pending: list[dict],
    output_path: Path,
    output_fieldnames: list[str],
    first_write: bool,
    zero_fill_fields: tuple[str, ...] = (),
) -> bool:
    if not pending:
        return first_write
    batch_df = pd.DataFrame(pending, columns=output_fieldnames)
    # Token counts that could not be computed (e.g. generation errors) arrive as None.
    # For the requested columns — used by the analysis projection — write integer 0
    # instead of a blank cell so the column stays fully numeric for aggregation.
    for field in zero_fill_fields:
        if field in batch_df.columns:
            batch_df[field] = (
                pd.to_numeric(batch_df[field], errors="coerce").fillna(0).astype("int64")
            )
    if first_write:
        batch_df.to_csv(output_path, index=False)
    else:
        batch_df.to_csv(output_path, index=False, mode="a", header=False)
    log(f"flushed {len(pending)} rows to {output_path}")
    return False


def parse_rows_spec(spec: str) -> list[int]:
    indices: set[int] = set()
    for raw_token in spec.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            start = int(start_str.strip())
            end = int(end_str.strip())
            if start > end:
                raise ValueError(f"invalid range (start > end): {token}")
            indices.update(range(start, end + 1))
        else:
            indices.add(int(token))
    return sorted(indices)


def format_duration(seconds: float) -> str:
    rounded = max(0, int(round(seconds)))
    minutes, secs = divmod(rounded, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def format_report_metric(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value)


def render_prompt(
    template_text: str,
    text_value: str,
) -> str:
    return template_text.replace("{{text}}", text_value)


def count_text_tokens(text_value: str, server_url: str) -> int | None:
    """Return the number of tokens in a raw pathology report via /tokenize.

    Tokenizes the report text alone (no chat template / special tokens) so the
    count reflects the report content rather than the surrounding prompt. Returns
    None if the tokenize request fails so a single bad call cannot abort a row.
    """
    tokenize_body = {
        "model": model_name,
        "prompt": text_value,
        "add_special_tokens": False,
    }
    tokenize_request = urllib.request.Request(
        f"{server_url}/tokenize",
        data=orjson.dumps(tokenize_body),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(tokenize_request, timeout=request_timeout) as response:
            tokenize_payload = orjson.loads(response.read())
    except Exception as exc:  # noqa: BLE001 - best-effort metric, never fatal
        log(f"text token count failed via {server_url}: {exc}")
        return None
    tokens = tokenize_payload.get("tokens")
    if tokens is not None:
        return len(tokens)
    return tokenize_payload.get("count")


parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--prompt-template")
parser.add_argument("--csv-file")
parser.add_argument("--output-csv")
parser.add_argument("--outputs")
parser.add_argument("--rows")
parser.add_argument("--server-url")
parser.add_argument("--model-name")
parser.add_argument("--concurrency", type=int)
parser.add_argument("--num-processors", type=int)
parser.add_argument("--request-timeout", type=float)
parser.add_argument("--seed", type=int)
parser.add_argument("--max-new-tokens", type=int)
parser.add_argument("--temperature", type=float)
parser.add_argument("--top-p", type=float)
parser.add_argument("--top-k", type=int)
parser.add_argument("--think-end-marker")
parser.add_argument("--enable-thinking")
parser.add_argument("--thinking-budget", type=int)
parser.add_argument("--repeat-exclude")
parser.add_argument("--repeat-exclude-flip-threshold", type=int)
parser.add_argument("--repeat-exclude-thinking")
parser.add_argument("--record-all-text", action="store_true")
args = parser.parse_args()

# Config keys mirror the long-flag names (dashes); underscores are accepted too.
VALID_CONFIG_KEYS = {
    "prompt-template",
    "csv-file",
    "output-csv",
    "outputs",
    "rows",
    "server-url",
    "model-name",
    "concurrency",
    "num-processors",
    "request-timeout",
    "seed",
    "max-new-tokens",
    "temperature",
    "top-p",
    "top-k",
    "think-end-marker",
    "enable-thinking",
    "thinking-budget",
    "repeat-exclude",
    "repeat-exclude-flip-threshold",
    "repeat-exclude-thinking",
    "record-all-text",
}

config_path_raw = args.config or os.environ.get("LLM_INFERENCE_CONFIG")
config: dict = {}
if config_path_raw is not None:
    config_path = Path(config_path_raw).expanduser()
    if not config_path.is_file():
        parser.error(f"--config file not found: {config_path}")
    loaded_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded_config, dict):
        parser.error(f"--config must contain a top-level mapping: {config_path}")
    # Normalize keys to the dash form so either naming style works in the file.
    config = {str(key).replace("_", "-"): value for key, value in loaded_config.items()}
    unknown_keys = sorted(set(config) - VALID_CONFIG_KEYS)
    if unknown_keys:
        log(f"warning: ignoring unknown config keys in {config_path}: {', '.join(unknown_keys)}")


def to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"1", "true", "yes", "on"}


def resolve(
    cli_value: object,
    env_key: str | None,
    config_key: str,
    default: object = None,
    cast=None,
):
    """Resolve one setting: explicit CLI flag > env var > config file > default.

    The default is assumed to already be the correct type and is returned as-is;
    cast is applied only to values sourced from the CLI, environment, or config.
    """
    if cli_value is not None:
        value = cli_value
    elif env_key is not None and env_key in os.environ:
        value = os.environ[env_key]
    elif config.get(config_key) is not None:
        # An empty YAML value (e.g. `seed:`) parses to None; treat it as unset.
        value = config[config_key]
    else:
        return default
    return cast(value) if cast is not None else value


prompt_template = resolve(args.prompt_template, "LLM_INFERENCE_PROMPT_TEMPLATE", "prompt-template")
csv_file = resolve(args.csv_file, "LLM_INFERENCE_CSV_FILE", "csv-file")
output_csv = resolve(args.output_csv, "LLM_INFERENCE_OUTPUT_CSV", "output-csv")
outputs_dir = resolve(args.outputs, "LLM_INFERENCE_OUTPUTS", "outputs")
rows_spec = resolve(args.rows, "LLM_INFERENCE_ROWS", "rows")
server_url_raw = resolve(args.server_url, "LLM_INFERENCE_SERVER_URL", "server-url")
model_name = resolve(args.model_name, "LLM_INFERENCE_MODEL_NAME", "model-name")
concurrency = resolve(args.concurrency, "LLM_INFERENCE_CONCURRENCY", "concurrency", default=2, cast=int)
if concurrency < 1:
    parser.error(f"--concurrency must be >= 1 (got {concurrency})")
num_processors = resolve(args.num_processors, "LLM_INFERENCE_NUM_PROCESSORS", "num-processors", default=2, cast=int)
if num_processors < 1:
    parser.error(f"--num-processors must be >= 1 (got {num_processors})")
request_timeout = resolve(args.request_timeout, "LLM_INFERENCE_REQUEST_TIMEOUT", "request-timeout", default=600.0, cast=float)
if request_timeout <= 0:
    parser.error(f"--request-timeout must be > 0 (got {request_timeout})")
seed = resolve(args.seed, "LLM_INFERENCE_SEED", "seed", default=None, cast=int)
max_new_tokens = resolve(args.max_new_tokens, "LLM_INFERENCE_MAX_NEW_TOKENS", "max-new-tokens", default=8192, cast=int)
temperature = resolve(args.temperature, "LLM_INFERENCE_TEMPERATURE", "temperature", default=1.0, cast=float)
if temperature < 0:
    parser.error(f"--temperature must be >= 0 (got {temperature})")
top_p = resolve(args.top_p, "LLM_INFERENCE_TOP_P", "top-p", default=0.95, cast=float)
if not 0 < top_p <= 1:
    parser.error(f"--top-p must be > 0 and <= 1 (got {top_p})")
top_k = resolve(args.top_k, "LLM_INFERENCE_TOP_K", "top-k", default=64, cast=int)
if top_k < -1:
    parser.error(f"--top-k must be 0, -1, or >= 1 (got {top_k})")
think_end_marker = resolve(args.think_end_marker, "LLM_INFERENCE_THINK_END_MARKER", "think-end-marker", default="<channel|>")
enable_thinking = resolve(args.enable_thinking, "LLM_INFERENCE_ENABLE_THINKING", "enable-thinking", default=True, cast=to_bool)
thinking_budget = resolve(args.thinking_budget, "LLM_INFERENCE_THINKING_BUDGET", "thinking-budget", default=None, cast=int)
if thinking_budget is not None and thinking_budget < 0:
    parser.error(f"--thinking-budget must be >= 0 (got {thinking_budget})")
repeat_exclude_raw = resolve(args.repeat_exclude, "LLM_INFERENCE_REPEAT_EXCLUDE", "repeat-exclude", default=None, cast=str)
repeat_exclude = None
repeat_exclude_template_paths: list[Path] = []
if repeat_exclude_raw is not None:
    try:
        repeat_exclude = int(repeat_exclude_raw)
    except ValueError:
        repeat_exclude_template_paths = [
            Path(path.strip()).expanduser()
            for path in repeat_exclude_raw.split(",")
            if path.strip()
        ]
        if not repeat_exclude_template_paths:
            parser.error("--repeat-exclude must be a number or CSV prompt template paths")
        repeat_exclude = len(repeat_exclude_template_paths)
    if repeat_exclude < 1:
        parser.error(f"--repeat-exclude must be >= 1 (got {repeat_exclude_raw})")
repeat_exclude_thinking_raw = resolve(
    args.repeat_exclude_thinking,
    "LLM_INFERENCE_REPEAT_EXCLUDE_THINKING",
    "repeat-exclude-thinking",
    default=None,
)
repeat_exclude_think = enable_thinking
if repeat_exclude_thinking_raw is not None:
    repeat_exclude_think = to_bool(repeat_exclude_thinking_raw)
# Minimum number of repeat runs that must come back "include" to flip an
# originally-excluded row to "include".
repeat_exclude_flip_threshold = resolve(
    args.repeat_exclude_flip_threshold,
    "LLM_INFERENCE_REPEAT_EXCLUDE_FLIP_THRESHOLD",
    "repeat-exclude-flip-threshold",
    default=1,
    cast=int,
)
if repeat_exclude_flip_threshold < 1:
    parser.error(
        "--repeat-exclude-flip-threshold must be >= 1 "
        f"(got {repeat_exclude_flip_threshold})"
    )
if repeat_exclude is not None and repeat_exclude_flip_threshold > repeat_exclude:
    parser.error(
        f"--repeat-exclude-flip-threshold ({repeat_exclude_flip_threshold}) cannot "
        f"exceed --repeat-exclude ({repeat_exclude}); it could never flip to include"
    )
record_all_text = args.record_all_text or resolve(
    None, "LLM_INFERENCE_RECORD_ALL_TEXT", "record-all-text", default=False, cast=to_bool
)

if prompt_template is None or server_url_raw is None:
    parser.error(
        "set prompt-template and server-url via flag, --config file, or "
        "the LLM_INFERENCE_PROMPT_TEMPLATE / LLM_INFERENCE_SERVER_URL env vars"
    )

server_urls = [u.strip().rstrip("/") for u in server_url_raw.split(",") if u.strip()]
if not server_urls:
    parser.error(f"no valid server URLs in --server-url {server_url_raw!r}")

if csv_file is None:
    parser.error("set csv-file via flag, --config file, or LLM_INFERENCE_CSV_FILE")
if repeat_exclude is None and repeat_exclude_thinking_raw is not None:
    parser.error("repeat-exclude-thinking requires repeat-exclude")

template_path = Path(prompt_template).expanduser()

if not template_path.is_file():
    print(f"File not found: {template_path}", file=sys.stderr)
    raise SystemExit(1)

primary_server_url = server_urls[0]
generation_semaphores = {
    server_url: threading.BoundedSemaphore(concurrency) for server_url in server_urls
}

if not model_name:
    log(f"no model name provided; querying {primary_server_url}/v1/models")
    with urllib.request.urlopen(
        f"{primary_server_url}/v1/models", timeout=request_timeout
    ) as models_response:
        models_payload = orjson.loads(models_response.read())
    models_data = models_payload.get("data") or []
    if not models_data:
        print(f"No models returned by {primary_server_url}/v1/models", file=sys.stderr)
        raise SystemExit(1)
    model_name = models_data[0]["id"]
    log(f"discovered model: {model_name}")

if config_path_raw is not None:
    log(f"using config file: {config_path_raw}")
log(f"using prompt template: {template_path}")
log(f"using servers: {server_urls}")
log(f"concurrency per server: {concurrency}")
log(f"processor threads: {num_processors}")
log(f"request timeout: {request_timeout:g}s")
log(f"seed: {seed if seed is not None else 'unset'}")
log(f"using model: {model_name}")
log(f"max new tokens: {max_new_tokens}")
log(f"temperature: {temperature:g}")
log(f"top-p: {top_p:g}")
log(f"top-k: {top_k}")
log(f"enable thinking: {enable_thinking}")
log(f"thinking budget: {thinking_budget if thinking_budget is not None else 'unset'}")
log(f"repeat exclude: {repeat_exclude if repeat_exclude is not None else 'disabled'}")
if repeat_exclude is not None:
    log(f"repeat exclude thinking: {repeat_exclude_think}")
    log(
        "repeat exclude flip threshold "
        f"(min include votes to flip): {repeat_exclude_flip_threshold}"
    )
    if repeat_exclude_template_paths:
        log(
            "repeat exclude prompt templates: "
            f"{', '.join(str(path) for path in repeat_exclude_template_paths)}"
        )
log(f"record all text: {record_all_text}")

template = template_path.read_text(encoding="utf-8")

if "{{text}}" not in template:
    print(f"Template file does not contain {{text}}: {template_path}", file=sys.stderr)
    raise SystemExit(1)

repeat_exclude_templates = []
for repeat_template_path in repeat_exclude_template_paths:
    if not repeat_template_path.is_file():
        print(f"File not found: {repeat_template_path}", file=sys.stderr)
        raise SystemExit(1)
    repeat_template = repeat_template_path.read_text(encoding="utf-8")
    if "{{text}}" not in repeat_template:
        print(
            f"Template file does not contain {{text}}: {repeat_template_path}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    repeat_exclude_templates.append(repeat_template)


def fire_request(
    prompt: str,
    server_url: str,
    request_context: str = "",
    request_seed: int | None = None,
    request_enable_thinking: bool | None = None,
) -> tuple[bytes, float]:
    if request_enable_thinking is None:
        request_enable_thinking = enable_thinking
    request_body = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "chat_template_kwargs": {"enable_thinking": request_enable_thinking},
    }
    if request_seed is not None:
        request_body["seed"] = request_seed
    if request_enable_thinking:
        request_body["skip_special_tokens"] = False
        if thinking_budget is not None:
            request_body["thinking_token_budget"] = thinking_budget

    request = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=orjson.dumps(request_body),
        headers={"Content-Type": "application/json"},
    )

    request_semaphore = generation_semaphores.get(server_url)
    request_start = time.perf_counter()
    try:
        if request_semaphore is None:
            request_start = time.perf_counter()
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
                raw_body = response.read()
        else:
            with request_semaphore:
                request_start = time.perf_counter()
                with urllib.request.urlopen(request, timeout=request_timeout) as response:
                    raw_body = response.read()
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        context = f" ({request_context})" if request_context else ""
        message = (
            f"generation request failed{context}: HTTP {exc.code} {exc.reason}; "
            f"url={server_url}/v1/chat/completions; model={model_name}; "
            f"prompt_chars={len(prompt)}; max_tokens={max_new_tokens}; "
            f"temperature={temperature:g}; top_p={top_p:g}; top_k={top_k}; "
            f"enable_thinking={request_enable_thinking}; "
            f"thinking_budget={thinking_budget}; "
            f"seed={request_seed}; "
            f"response_body={error_body[:2000]}"
        )
        if exc.code == 400 and "maximum context length" in error_body:
            raise RecoverableGenerationError(message) from exc
        raise RuntimeError(message) from exc
    request_elapsed = time.perf_counter() - request_start
    return raw_body, request_elapsed


def reasoning_trace_text(result: dict[str, Any]) -> str:
    full_generated_text = result.get("full_generated_text") or ""
    if think_end_marker in full_generated_text:
        trace = full_generated_text.split(think_end_marker, 1)[0].strip()
        if trace.startswith("<|channel>thought"):
            trace = trace.removeprefix("<|channel>thought").strip()
        return trace
    return ""


def process_payload(
    raw_body: bytes,
    request_elapsed: float,
    server_url: str,
    payload_enable_thinking: bool | None = None,
    log_context: str = "",
) -> dict:
    if payload_enable_thinking is None:
        payload_enable_thinking = enable_thinking
    payload = orjson.loads(raw_body)
    choice = payload["choices"][0]
    message = choice["message"]
    response_text = message.get("content") or ""
    reasoning_content = (
        message.get("reasoning_content")
        or choice.get("reasoning_content")
        or message.get("reasoning")
        or choice.get("reasoning")
    )
    usage = payload.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    output_count = output_tokens if isinstance(output_tokens, int) else 0
    finish_reason = choice.get("finish_reason")

    # When the server splits reasoning into its own field, stitch it back together
    # with the think-end marker so the marker-based parsing below behaves the same
    # as when the model emits a single combined stream.
    if payload_enable_thinking and reasoning_content:
        full_generated_text = f"{reasoning_content}{think_end_marker}{response_text}"
    else:
        full_generated_text = response_text

    marker_index = full_generated_text.find(think_end_marker)
    if marker_index != -1:
        # Parse only the post-think answer span.
        parse_source = full_generated_text[marker_index + len(think_end_marker) :]
        source_label = "after think marker"
    elif payload_enable_thinking:
        # Thinking enabled but no marker emitted: parse the whole response.
        parse_source = full_generated_text
        source_label = "full response; no think marker found"
    else:
        parse_source = full_generated_text
        source_label = "full response"

    parsed_response = parse_response_source(parse_source, source_label)
    final_answer = parsed_response.final_answer or None
    parsed_json = parsed_response.parsed_json
    parsed_reasoning_found = bool(reasoning_text_from_response(parse_source, parsed_json))
    parsed_reasoning_word_count = reasoning_word_count_from_response(parse_source, parsed_json)
    parsed_reasoning_trace_marker = reasoning_response_has_trace_marker(parse_source, parsed_json)
    json_response_word_count = len(parse_source.split()) if parse_source else 0
    json_parse_failed = not parsed_response.strict_json_ok
    json_parse_errors = parsed_response.parse_error if json_parse_failed else None

    parse_status = "ok" if final_answer is not None else "fail"
    prefix = f"{log_context} <- " if log_context else ""
    log(
        f"{prefix}{server_url} responded in {request_elapsed:.3f}s "
        f"({output_count} tokens); "
        f"parse={parse_status}, final_answer={final_answer!r}"
    )

    return {
        "full_generated_text": full_generated_text,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "finish_reason": finish_reason,
        "final_answer": final_answer,
        "json_parse_errors": json_parse_errors,
        "json_parse_failed": json_parse_failed,
        "strict_json_ok": parsed_response.strict_json_ok,
        "parse_method": parsed_response.parse_method,
        "parse_error_type": parsed_response.parse_error_type,
        "final_answer_count": parsed_response.final_answer_count,
        "match_ids": ";".join(sorted(parsed_response.match_ids)),
        "reasoning_found": parsed_reasoning_found,
        "reasoning_word_count": parsed_reasoning_word_count,
        "json_response_word_count": json_response_word_count,
        "reasoning_le_200_words": bool(
            parsed_reasoning_found and parsed_reasoning_word_count <= 200
        ),
        "reasoning_gt_200_words": parsed_reasoning_found and parsed_reasoning_word_count > 200,
        "reasoning_gt_300_words": parsed_reasoning_found and parsed_reasoning_word_count > 300,
        "reasoning_trace_marker": parsed_reasoning_trace_marker,
    }


if csv_file is not None:
    csv_path = Path(csv_file).expanduser()
    if not csv_path.is_file():
        print(f"File not found: {csv_path}", file=sys.stderr)
        raise SystemExit(1)

    if outputs_dir:
        outputs_path = Path(outputs_dir).expanduser()
        outputs_path.mkdir(parents=True, exist_ok=True)
    else:
        outputs_path = None

    if output_csv is None:
        timestamp = RUN_START_DT.astimezone().strftime("%Y%m%d_%H%M%S")
        seed_fragment = f".s{seed}" if seed is not None else ""
        thinking_fragment = "think" if enable_thinking else "nothink"
        default_name = (
            f"run.{thinking_fragment}.{csv_path.stem}.{template_path.stem}"
            f"{seed_fragment}.{timestamp}.csv"
        )
        if outputs_path is not None:
            output_path = outputs_path / default_name
        else:
            output_path = csv_path.with_name(default_name)
    else:
        output_path = Path(output_csv).expanduser()
        if not output_path.is_absolute() and outputs_path is not None:
            output_path = outputs_path / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output_path.with_suffix(".txt")
    repeats_output_path = (
        output_path.with_suffix(".repeats.csv") if repeat_exclude is not None else None
    )
    analysis_output_path = output_path.with_name(f"{output_path.stem}_analysis.csv")
    # Sidecar dir for responses too long for an Excel cell; created lazily on first spill.
    long_text_dir = output_path.with_name(f"{output_path.stem}_responses")
    full_prompts_dir = None
    if record_all_text:
        full_prompts_dir = output_path.with_name(f"{output_path.stem}_fullprompts")
        full_prompts_dir.mkdir(parents=True, exist_ok=True)

    log(f"using csv file: {csv_path}")
    log(f"writing output csv to: {output_path}")
    log(f"writing PHI-free analysis csv to: {analysis_output_path}")
    log(f"spilling responses over {EXCEL_CELL_LIMIT} chars to sidecar files in: {long_text_dir}")
    if repeats_output_path is not None:
        log(f"writing repeat output csv to: {repeats_output_path}")
    if full_prompts_dir is not None:
        log(f"writing full prompts to: {full_prompts_dir}")
    log(f"writing run metadata to: {metadata_path}")

    df_in = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    original_fieldnames = list(df_in.columns)
    if "text" not in original_fieldnames:
        print(f"CSV file is missing required 'text' column: {csv_path}", file=sys.stderr)
        raise SystemExit(1)

    total_rows = len(df_in)

    if rows_spec:
        try:
            selected_indices = parse_rows_spec(rows_spec)
        except ValueError as exc:
            print(f"invalid --rows spec {rows_spec!r}: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        out_of_range = [i for i in selected_indices if i < 1 or i > total_rows]
        if out_of_range:
            print(
                f"--rows spec references rows outside 1..{total_rows}: {out_of_range}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        df_in = df_in.iloc[[i - 1 for i in selected_indices]].copy()
        df_in.index = selected_indices
        log(f"--rows {rows_spec} selected {len(df_in)} of {total_rows} rows")
    else:
        df_in.index = range(1, total_rows + 1)

    has_reportability = "reportability_final" in original_fieldnames
    log(f"processing {len(df_in)} rows; reportability_final present: {has_reportability}")

    prepended_fields = [
        "file_row",
        "llm_response",
        "reasoning_trace",
        "parse_errors",
        "final_answer",
        "strict_json_ok",
        "parse_method",
        "parse_error_type",
        "final_answer_count",
        "match_ids",
        "reasoning_word_count",
        "json_response_word_count",
        "reasoning_found",
        "reasoning_le_200_words",
        "reasoning_gt_200_words",
        "reasoning_gt_300_words",
        "reasoning_trace_marker",
    ]
    if repeat_exclude is not None:
        prepended_fields.extend(["repeat_include_count", "repeats_run"])
    prepended_fields.extend(["finish_reason", "prompt_tokens", "output_tokens"])
    if repeat_exclude is not None:
        # Initial response tokens + every repeat's tokens, placed right after output_tokens.
        prepended_fields.append("output_tokens_total")
    if record_all_text:
        prepended_fields.append("text_tokens")
    appended_fields = ["TP", "TN", "FP", "FN"] if has_reportability else []
    output_fieldnames = prepended_fields + original_fieldnames + appended_fields
    # No reasoning_trace column here: it is just the pre-think slice of llm_response,
    # so it is redundant, and these traces routinely blow past Excel's cell limit.
    repeats_fieldnames = [
        "file_row",
        "llm_response",
        "parse_errors",
        "final_answer",
        "finish_reason",
        "prompt_tokens",
        "output_tokens",
    ]
    # PHI-free, schema-agnostic, LABEL-FREE analysis projection. Numeric / derived /
    # criterion-id columns only — enough to compute the confusion matrix, slice errors by
    # the model's own cited criterion ids (EX###/SI###/GI### from match_ids), sweep an
    # operating point, and check JSON / length health. Carries NO input categorical column
    # (cancer type, site, study, histology) so the file reveals nothing about a particular
    # cancer type and works on any holdout schema. Excludes every
    # free-text / identifier column (patient_id, text, llm_response, reasoning_trace,
    # parse_errors). Intersected with output_fieldnames so columns a given run
    # lacks (e.g. repeat_include_count without --repeat-exclude) are simply skipped.
    analysis_candidate_fields = [
        "file_row",
        "reportability_final",
        "final_answer",
        "final_answer_count",
        "repeat_include_count",
        "repeats_run",
        "match_ids",
        "TP",
        "TN",
        "FP",
        "FN",
        "strict_json_ok",
        "parse_method",
        "parse_error_type",
        "reasoning_word_count",
        "json_response_word_count",
        "reasoning_trace_marker",
        "finish_reason",
        "prompt_tokens",
        "output_tokens",
        "output_tokens_total",
    ]
    analysis_fieldnames = [f for f in analysis_candidate_fields if f in output_fieldnames]
    # In the analysis projection, a row that failed to produce token counts should read
    # 0 rather than blank so these columns aggregate cleanly. (output_tokens_total only
    # exists with --repeat-exclude; the others are always present.)
    analysis_zero_fill_fields = tuple(
        f
        for f in ("prompt_tokens", "output_tokens", "output_tokens_total")
        if f in analysis_fieldnames
    )

    totals = {
        "TP": 0,
        "TN": 0,
        "FP": 0,
        "FN": 0,
        "Strict_JSON_parse_errors": 0,
        "Regex_recovered": 0,
        "No_final_answer": 0,
        "Multiple_final_answer": 0,
        # Rows where neither strict JSON nor the regex fallback yielded exactly one
        # final label (parse_method == "none"): the no-answer, multiple-answer, and
        # invalid-answer cases, all of which default the row to "include".
        "Parser_rejected": 0,
        "Repeat_JSON_parse_errors": 0,
        "Repeat_exclude_original_excludes": 0,
        "Repeat_exclude_flipped_to_include": 0,
        "reasoning_word_count_sum": 0,
        "json_response_word_count_sum": 0,
        "reasoning_found_count": 0,
        "reasoning_word_count_max": 0,
        "reasoning_le_200_count": 0,
        "reasoning_gt_200_count": 0,
        "reasoning_gt_300_count": 0,
        "reasoning_trace_marker_count": 0,
    }
    parse_error_type_counts: dict[str, int] = {}
    total_prompt_tokens = 0
    total_output_tokens = 0

    total_count = len(df_in)
    num_workers = len(server_urls) * concurrency
    flush_threshold = 10
    metadata_template = template
    metadata_lines = [
        "# llm_inference run metadata",
        "",
        "[run]",
        f"start_utc = {RUN_START_DT.isoformat()}",
        "status = started",
        f"hostname = {platform.node()}",
        f"python_version = {platform.python_version()}",
        f"platform = {platform.platform()}",
        f"argv = {sys.argv!r}",
        "",
        "[config]",
        f"config_file = {config_path_raw or ''}",
        f"prompt_template = {template_path}",
        f"csv_file = {csv_path}",
        f"output_csv = {output_path}",
        f"outputs_dir = {outputs_path if outputs_path is not None else ''}",
        f"rows_spec = {rows_spec or ''}",
        f"server_urls = {','.join(server_urls)}",
        f"concurrency = {concurrency}",
        f"num_workers = {num_workers}",
        f"num_processors = {num_processors}",
        f"request_timeout = {request_timeout:g}",
        f"seed = {'' if seed is None else seed}",
        f"model_name = {model_name}",
        f"max_new_tokens = {max_new_tokens}",
        f"temperature = {temperature:g}",
        f"top_p = {top_p:g}",
        f"top_k = {top_k}",
        f"think_end_marker = {think_end_marker}",
        f"enable_thinking = {enable_thinking}",
        f"thinking_budget = {thinking_budget if thinking_budget is not None else ''}",
        f"repeat_exclude = {repeat_exclude_raw or ''}",
        "repeat_exclude_prompt_templates = "
        f"{','.join(str(path) for path in repeat_exclude_template_paths)}",
        f"repeat_exclude_flip_threshold = {repeat_exclude_flip_threshold}",
        f"repeat_exclude_think = {repeat_exclude_think if repeat_exclude is not None else ''}",
        f"record_all_text = {record_all_text}",
        "",
        "[data]",
        f"total_rows_in_csv = {total_rows}",
        f"rows_to_process = {total_count}",
        f"has_reportability_final = {has_reportability}",
        "",
        "[prompt_template_text]",
        metadata_template,
    ]
    metadata_path.write_text("\n".join(metadata_lines) + "\n", encoding="utf-8")
    log(f"wrote initial run metadata to {metadata_path}")

    log(
        f"dispatching {total_count} rows across {len(server_urls)} server(s) "
        f"x {concurrency} generation request(s) = {num_workers} dispatcher(s), "
        f"{num_processors} processor thread(s); "
        f"CSV flush every {flush_threshold} contiguous rows"
    )

    row_positions = list(enumerate(df_in.iterrows(), start=1))

    task_queue: queue.Queue = queue.Queue()
    payload_queue: queue.Queue = queue.Queue(maxsize=max(num_workers * 2, num_processors))
    result_queue: queue.Queue = queue.Queue()

    for position, (source_row_index, row) in row_positions:
        task_queue.put((position, source_row_index, row))
    for _ in range(num_workers):
        task_queue.put(None)

    progress_lock = threading.Lock()
    completed_rows = {"count": 0}
    stop_event = threading.Event()

    def enqueue_payload(payload_item: tuple) -> None:
        while not stop_event.is_set():
            try:
                payload_queue.put(payload_item, timeout=0.5)
                return
            except queue.Full:
                continue

    def recover_generation_row(
        source_row_index: int,
        row: pd.Series,
        error: RecoverableGenerationError,
    ) -> tuple[dict, dict]:
        message = str(error)
        result = {
            "effective_final_answer": "include",
            "prompt_tokens": None,
            "output_tokens": None,
            "json_parse_failed": True,
            "strict_json_ok": False,
            "parse_method": "none",
            "parse_error_type": "generation_error",
            "final_answer_count": 0,
            "reasoning_word_count": 0,
            "json_response_word_count": 0,
            "reasoning_found": False,
            "reasoning_le_200_words": False,
            "reasoning_gt_200_words": False,
            "reasoning_gt_300_words": False,
            "reasoning_trace_marker": False,
            "repeat_json_parse_errors": 0,
            "repeat_exclude_original_exclude": False,
            "repeat_exclude_flipped_to_include": False,
        }
        out_row = row.to_dict()
        out_row["file_row"] = source_row_index
        out_row["llm_response"] = ""
        out_row["reasoning_trace"] = ""
        out_row["parse_errors"] = message
        out_row["final_answer"] = "include"
        out_row["strict_json_ok"] = False
        out_row["parse_method"] = "none"
        out_row["parse_error_type"] = "generation_error"
        out_row["final_answer_count"] = 0
        out_row["match_ids"] = ""
        out_row["reasoning_word_count"] = 0
        out_row["json_response_word_count"] = 0
        out_row["reasoning_found"] = False
        out_row["reasoning_le_200_words"] = False
        out_row["reasoning_gt_200_words"] = False
        out_row["reasoning_gt_300_words"] = False
        out_row["reasoning_trace_marker"] = False
        if repeat_exclude is not None:
            out_row["repeat_include_count"] = 0
            out_row["repeats_run"] = 0
        out_row["finish_reason"] = "recoverable_error"
        out_row["prompt_tokens"] = None
        out_row["output_tokens"] = None
        if repeat_exclude is not None:
            # Generation failed before any tokens were produced; no total to report.
            out_row["output_tokens_total"] = None
        out_row["_repeat_rows"] = []
        if record_all_text:
            out_row["text_tokens"] = None
            if full_prompts_dir is not None:
                full_prompt_file = (
                    full_prompts_dir
                    / f"{source_row_index}_{template_path.stem}.txt"
                )
                full_prompt_file.write_text(
                    render_prompt(template, str(row.get("text") or "")),
                    encoding="utf-8",
                )
        return result, out_row

    def dispatcher(server_url_for_thread: str) -> None:
        while True:
            if stop_event.is_set():
                return
            item = task_queue.get()
            if item is None or stop_event.is_set():
                return
            position, source_row_index, row = item
            text_value = str(row.get("text") or "")
            prompt = render_prompt(template, text_value)
            row_context = f"row {position}/{total_count}"
            if source_row_index != position:
                row_context += f" (source row {source_row_index})"
            request_seed = seed
            seed_context = f", seed {request_seed}" if request_seed is not None else ""
            log(
                f"{row_context} -> {server_url_for_thread}: "
                f"prompt {len(prompt)} chars{seed_context}"
            )
            try:
                raw_body, elapsed = fire_request(
                    prompt,
                    server_url_for_thread,
                    request_context=row_context,
                    request_seed=request_seed,
                )
            except RecoverableGenerationError as exc:
                log(f"{row_context} recoverable generation error; marking include: {exc}")
                result, out_row = recover_generation_row(source_row_index, row, exc)
                result_queue.put((position, row, result, out_row, None))
                continue
            except Exception as exc:  # re-raised in main thread
                stop_event.set()
                result_queue.put((position, row, None, None, exc))
                return

            if stop_event.is_set():
                return
            payload_item = (
                position, source_row_index, row, server_url_for_thread,
                row_context, prompt, raw_body, elapsed,
            )
            enqueue_payload(payload_item)

    def processor_worker() -> None:
        while True:
            item = payload_queue.get()
            if item is None:
                return
            (
                position, source_row_index, row, src_server_url,
                row_context, prompt, raw_body, request_elapsed,
            ) = item
            try:
                result = process_payload(
                    raw_body, request_elapsed, src_server_url,
                    payload_enable_thinking=enable_thinking,
                    log_context=row_context,
                )
                effective_final_answer = result["final_answer"]
                repeat_rows: list[dict[str, Any]] = []
                repeat_include_count = 0
                repeat_json_parse_errors = 0
                if repeat_exclude is not None and result["final_answer"] == "exclude":
                    text_value = str(row.get("text") or "")
                    repeat_templates = repeat_exclude_templates or [template] * repeat_exclude
                    for repeat_number, repeat_template in enumerate(
                        repeat_templates,
                        start=1,
                    ):
                        prompt = render_prompt(repeat_template, text_value)
                        repeat_seed = (
                            seed + repeat_number if seed is not None else None
                        )
                        repeat_raw_body, repeat_elapsed = fire_request(
                            prompt,
                            src_server_url,
                            request_context=f"{row_context} repeat {repeat_number}",
                            request_seed=repeat_seed,
                            request_enable_thinking=repeat_exclude_think,
                        )
                        repeat_result = process_payload(
                            repeat_raw_body,
                            repeat_elapsed,
                            src_server_url,
                            payload_enable_thinking=repeat_exclude_think,
                            log_context=(
                                f"{row_context} repeat "
                                f"{repeat_number}/{repeat_exclude}"
                            ),
                        )
                        if repeat_result["json_parse_failed"]:
                            repeat_json_parse_errors += 1
                        if repeat_result["final_answer"] == "include":
                            repeat_include_count += 1
                        repeat_rows.append(
                            {
                                "file_row": source_row_index,
                                "llm_response": repeat_result["full_generated_text"],
                                "parse_errors": (
                                    repeat_result["json_parse_errors"] or ""
                                ),
                                "final_answer": repeat_result["final_answer"] or "",
                                "finish_reason": repeat_result["finish_reason"],
                                "prompt_tokens": repeat_result["prompt_tokens"],
                                "output_tokens": repeat_result["output_tokens"],
                            }
                        )
                        # Once enough repeats vote "include", the row has already
                        # flipped; stop early instead of running the remaining repeats.
                        if repeat_include_count >= repeat_exclude_flip_threshold:
                            log(
                                f"{row_context} repeat-exclude reached "
                                f"{repeat_include_count}/{repeat_exclude_flip_threshold} "
                                f"include votes after {repeat_number} repeat(s); "
                                "flipping to include and skipping remaining"
                            )
                            break
                    result["repeat_json_parse_errors"] = repeat_json_parse_errors
                    if repeat_include_count >= repeat_exclude_flip_threshold:
                        effective_final_answer = "include"
                    result["effective_final_answer"] = effective_final_answer
                    result["repeat_include_count"] = repeat_include_count
                    result["repeats_run"] = len(repeat_rows)
                    result["repeat_exclude_original_exclude"] = True
                    result["repeat_exclude_flipped_to_include"] = (
                        effective_final_answer == "include"
                    )
                else:
                    result["repeat_json_parse_errors"] = 0
                    result["effective_final_answer"] = effective_final_answer
                    result["repeat_include_count"] = 0
                    result["repeats_run"] = 0
                    result["repeat_exclude_original_exclude"] = False
                    result["repeat_exclude_flipped_to_include"] = False

                with progress_lock:
                    completed_rows["count"] += 1
                    progress_done = completed_rows["count"]
                progress_elapsed = time.perf_counter() - RUN_START_PERF
                estimated_total = progress_elapsed * total_count / progress_done
                estimated_left = max(0.0, estimated_total - progress_elapsed)
                eta_text = format_duration(estimated_left)
                log(
                    f"{row_context} completed including repeats "
                    f"({progress_done}/{total_count}); "
                    f"elapsed_progress={format_duration(progress_elapsed)}, "
                    f"estimated_time_left={eta_text}"
                )

                out_row = row.to_dict()
                out_row["file_row"] = source_row_index
                out_row["llm_response"] = result["full_generated_text"]
                out_row["reasoning_trace"] = reasoning_trace_text(result)
                out_row["parse_errors"] = result["json_parse_errors"] or ""
                out_row["final_answer"] = effective_final_answer or ""
                out_row["strict_json_ok"] = result["strict_json_ok"]
                out_row["parse_method"] = result["parse_method"]
                out_row["parse_error_type"] = result["parse_error_type"]
                out_row["final_answer_count"] = result["final_answer_count"]
                out_row["match_ids"] = result["match_ids"]
                out_row["reasoning_word_count"] = result["reasoning_word_count"]
                out_row["json_response_word_count"] = result["json_response_word_count"]
                out_row["reasoning_found"] = result["reasoning_found"]
                out_row["reasoning_le_200_words"] = result["reasoning_le_200_words"]
                out_row["reasoning_gt_200_words"] = result["reasoning_gt_200_words"]
                out_row["reasoning_gt_300_words"] = result["reasoning_gt_300_words"]
                out_row["reasoning_trace_marker"] = result["reasoning_trace_marker"]
                if repeat_exclude is not None:
                    out_row["repeat_include_count"] = result["repeat_include_count"]
                    out_row["repeats_run"] = result["repeats_run"]
                out_row["finish_reason"] = result["finish_reason"]
                out_row["prompt_tokens"] = result["prompt_tokens"]
                out_row["output_tokens"] = result["output_tokens"]
                if repeat_exclude is not None:
                    base_output_tokens = (
                        result["output_tokens"]
                        if isinstance(result["output_tokens"], int)
                        else 0
                    )
                    out_row["output_tokens_total"] = base_output_tokens + sum(
                        repeat_row["output_tokens"]
                        for repeat_row in repeat_rows
                        if isinstance(repeat_row["output_tokens"], int)
                    )
                out_row["_repeat_rows"] = repeat_rows
                if record_all_text:
                    report_text = str(row.get("text") or "")
                    out_row["text_tokens"] = count_text_tokens(
                        report_text, src_server_url
                    )
                    if full_prompts_dir is not None:
                        # Re-render from the row: `prompt` may have been reassigned
                        # by the repeat-exclude loop above. Write each full prompt to
                        # its own text file so embedded newlines stay intact.
                        full_prompt_file = (
                            full_prompts_dir
                            / f"{source_row_index}_{template_path.stem}.txt"
                        )
                        full_prompt_file.write_text(
                            render_prompt(template, report_text),
                            encoding="utf-8",
                        )
            except Exception as exc:
                stop_event.set()
                result_queue.put((position, row, None, None, exc))
                return
            result_queue.put((position, row, result, out_row, None))

    dispatcher_threads = [
        threading.Thread(
            target=dispatcher,
            args=(url,),
            daemon=True,
            name=f"dispatcher:{url}#{slot}",
        )
        for url in server_urls
        for slot in range(concurrency)
    ]
    processor_threads = [
        threading.Thread(
            target=processor_worker,
            daemon=True,
            name=f"processor#{i}",
        )
        for i in range(num_processors)
    ]
    for t in dispatcher_threads:
        t.start()
    for t in processor_threads:
        t.start()

    def shutdown_workers(timeout_each: float | None = None) -> None:
        """Stop dispatchers before sending processor sentinels."""
        stop_event.set()
        for t in dispatcher_threads:
            t.join(timeout=timeout_each) if timeout_each else t.join()
        for _ in processor_threads:
            try:
                if timeout_each:
                    payload_queue.put(None, timeout=timeout_each)
                else:
                    payload_queue.put(None)
            except queue.Full:
                pass
        for t in processor_threads:
            t.join(timeout=timeout_each) if timeout_each else t.join()

    completed: dict[int, dict] = {}
    next_to_emit = 1
    pending_flush: list[dict] = []
    pending_repeat_flush: list[dict] = []
    first_write = True
    repeats_first_write = True
    analysis_first_write = True
    rows_processed = 0

    def spill_long_fields(row: dict, key_suffix: str) -> None:
        """Cap Excel-overflowing text fields in-place, writing full text to sidecars.

        Any cell past EXCEL_CELL_LIMIT chars is truncated by Excel, and the embedded
        newlines in these fields make the overflow spill into later rows and wreck the
        sheet. Keep the tail plus a pointer in the CSV; preserve the full text on disk.
        Sidecar names carry the output-CSV stem, the column, and the row so a file lifted
        out of its directory is still traceable back to its run, field, and source row.

        Budgeting goes through excel_cell_length(), so a kept tail full of newlines (which
        Excel counts as CR+LF) still lands inside one cell — and the marker's own length
        and trailing newline are charged against the same budget.
        """
        for field in EXCEL_OVERFLOW_FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or excel_cell_length(value) <= EXCEL_CELL_LIMIT:
                continue
            long_text_dir.mkdir(parents=True, exist_ok=True)
            sidecar_path = long_text_dir / f"{output_path.stem}_{field}_{key_suffix}.txt"
            sidecar_path.write_text(value, encoding="utf-8")
            # Keep the tail (the post-think JSON answer lives at the end); the leading
            # marker flags that the head was dropped and points to the full text on disk.
            marker = (
                f"[start truncated to fit Excel's {EXCEL_CELL_LIMIT}-char cell; "
                f"full text in {long_text_dir.name}/{sidecar_path.name}] ...\n"
            )
            # Trim the head until the marker + tail fit one Excel cell by Excel's own
            # count (newlines = 2 chars), with a small margin below the hard limit. The
            # dropped prefix may itself contain newlines, so this converges in one pass.
            budget = EXCEL_CELL_LIMIT - EXCEL_CELL_SAFETY_MARGIN
            tail = value
            while excel_cell_length(marker + tail) > budget:
                overflow = excel_cell_length(marker + tail) - budget
                tail = tail[overflow:]
            row[field] = marker + tail
            log(
                f"{field} exceeded Excel cell limit "
                f"({excel_cell_length(value)} Excel chars, {len(value)} raw); "
                f"wrote full text to {sidecar_path}"
            )

    for _ in range(total_count):
        (position, row, result, out_row, error) = result_queue.get()
        if error is not None:
            stop_event.set()
            shutdown_workers(timeout_each=0.5)
            raise error

        final_answer = result["effective_final_answer"]

        if isinstance(result["prompt_tokens"], int):
            total_prompt_tokens += result["prompt_tokens"]
        if isinstance(result["output_tokens"], int):
            total_output_tokens += result["output_tokens"]

        if result["json_parse_failed"]:
            totals["Strict_JSON_parse_errors"] += 1
        if result["parse_method"] == "regex":
            totals["Regex_recovered"] += 1
        if result["final_answer_count"] == 0:
            totals["No_final_answer"] += 1
        elif result["final_answer_count"] > 1:
            totals["Multiple_final_answer"] += 1
        if result["parse_method"] == "none":
            totals["Parser_rejected"] += 1
        parse_error_type = result.get("parse_error_type") or ""
        if parse_error_type and parse_error_type != "strict":
            parse_error_type_counts[parse_error_type] = parse_error_type_counts.get(parse_error_type, 0) + 1
        totals["Repeat_JSON_parse_errors"] += result["repeat_json_parse_errors"]
        if result["repeat_exclude_original_exclude"]:
            totals["Repeat_exclude_original_excludes"] += 1
        if result["repeat_exclude_flipped_to_include"]:
            totals["Repeat_exclude_flipped_to_include"] += 1
        reasoning_count = int(result.get("reasoning_word_count") or 0)
        totals["json_response_word_count_sum"] += int(result.get("json_response_word_count") or 0)
        if result.get("reasoning_found"):
            totals["reasoning_found_count"] += 1
            totals["reasoning_word_count_sum"] += reasoning_count
            totals["reasoning_word_count_max"] = max(
                totals["reasoning_word_count_max"],
                reasoning_count,
            )
        if result.get("reasoning_le_200_words"):
            totals["reasoning_le_200_count"] += 1
        if result.get("reasoning_gt_200_words"):
            totals["reasoning_gt_200_count"] += 1
        if result.get("reasoning_gt_300_words"):
            totals["reasoning_gt_300_count"] += 1
        if result.get("reasoning_trace_marker"):
            totals["reasoning_trace_marker_count"] += 1

        if has_reportability:
            label = row.get("reportability_final") or ""
            effective_answer = final_answer if final_answer else "include"
            tp = 1 if (effective_answer == "include" and label == "Reportable") else 0
            tn = 1 if (effective_answer == "exclude" and label == "Non-Reportable") else 0
            fp = 1 if (effective_answer == "include" and label == "Non-Reportable") else 0
            fn = 1 if (effective_answer == "exclude" and label == "Reportable") else 0
            out_row["TP"] = tp
            out_row["TN"] = tn
            out_row["FP"] = fp
            out_row["FN"] = fn
            totals["TP"] += tp
            totals["TN"] += tn
            totals["FP"] += fp
            totals["FN"] += fn

        completed[position] = out_row

        while next_to_emit in completed:
            completed_row = completed.pop(next_to_emit)
            row_id = completed_row.get("file_row")
            repeat_rows = completed_row.pop("_repeat_rows", [])
            for repeat_index, repeat_row in enumerate(repeat_rows, start=1):
                spill_long_fields(repeat_row, f"row{row_id}_repeat{repeat_index}")
            pending_repeat_flush.extend(repeat_rows)
            spill_long_fields(completed_row, f"row{row_id}")
            pending_flush.append(completed_row)
            next_to_emit += 1
            rows_processed += 1

        if len(pending_flush) >= flush_threshold:
            first_write = flush_pending_rows(
                pending_flush, output_path, output_fieldnames, first_write
            )
            analysis_first_write = flush_pending_rows(
                pending_flush,
                analysis_output_path,
                analysis_fieldnames,
                analysis_first_write,
                zero_fill_fields=analysis_zero_fill_fields,
            )
            if has_reportability:
                log(
                    "current confusion matrix: "
                    f"TP={totals['TP']}, TN={totals['TN']}, "
                    f"FP={totals['FP']}, FN={totals['FN']}"
                )
            pending_flush = []
        if (
            repeats_output_path is not None
            and len(pending_repeat_flush) >= flush_threshold
        ):
            repeats_first_write = flush_pending_rows(
                pending_repeat_flush,
                repeats_output_path,
                repeats_fieldnames,
                repeats_first_write,
            )
            pending_repeat_flush = []

    shutdown_workers()

    if pending_flush:
        first_write = flush_pending_rows(
            pending_flush, output_path, output_fieldnames, first_write
        )
        analysis_first_write = flush_pending_rows(
            pending_flush, analysis_output_path, analysis_fieldnames, analysis_first_write
        )
        if has_reportability:
            log(
                "current confusion matrix: "
                f"TP={totals['TP']}, TN={totals['TN']}, "
                f"FP={totals['FP']}, FN={totals['FN']}"
            )
        pending_flush = []
    if repeats_output_path is not None and pending_repeat_flush:
        repeats_first_write = flush_pending_rows(
            pending_repeat_flush,
            repeats_output_path,
            repeats_fieldnames,
            repeats_first_write,
        )
        pending_repeat_flush = []

    if first_write:
        pd.DataFrame([], columns=output_fieldnames).to_csv(output_path, index=False)
    if analysis_first_write:
        pd.DataFrame([], columns=analysis_fieldnames).to_csv(analysis_output_path, index=False)
    if repeats_output_path is not None and repeats_first_write:
        pd.DataFrame([], columns=repeats_fieldnames).to_csv(
            repeats_output_path,
            index=False,
        )

    tp = totals["TP"]
    tn = totals["TN"]
    fp = totals["FP"]
    fn = totals["FN"]
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else None
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    fnr = fn / (fn + tp) if (fn + tp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    reasoning_avg = (
        totals["reasoning_word_count_sum"] / totals["reasoning_found_count"]
        if totals["reasoning_found_count"]
        else None
    )
    json_response_avg = (
        totals["json_response_word_count_sum"] / rows_processed if rows_processed else None
    )
    reasoning_le_200_pct = (
        totals["reasoning_le_200_count"] / totals["reasoning_found_count"]
        if totals["reasoning_found_count"]
        else None
    )
    reasoning_gt_200_pct = (
        totals["reasoning_gt_200_count"] / totals["reasoning_found_count"]
        if totals["reasoning_found_count"]
        else None
    )
    reasoning_gt_300_pct = (
        totals["reasoning_gt_300_count"] / totals["reasoning_found_count"]
        if totals["reasoning_found_count"]
        else None
    )

    metric_rows = [
        ("TP", tp),
        ("TN", tn),
        ("FP", fp),
        ("FN", fn),
        ("Strict_JSON_parse_errors", totals["Strict_JSON_parse_errors"]),
        ("Avg_reasoning_words", reasoning_avg),
        ("Avg_JSON_response_words", json_response_avg),
        ("Reasoning_word_count_avg", reasoning_avg),
        ("Reasoning_word_count_max", totals["reasoning_word_count_max"]),
        ("Reasoning_found_count", totals["reasoning_found_count"]),
        ("Reasoning_le_200_count", totals["reasoning_le_200_count"]),
        ("Reasoning_le_200_pct", reasoning_le_200_pct),
        ("Reasoning_gt_200_count", totals["reasoning_gt_200_count"]),
        ("Reasoning_gt_200_pct", reasoning_gt_200_pct),
        ("Reasoning_gt_300_count", totals["reasoning_gt_300_count"]),
        ("Reasoning_gt_300_pct", reasoning_gt_300_pct),
        ("Reasoning_trace_marker_count", totals["reasoning_trace_marker_count"]),
        ("Regex_recovered", totals["Regex_recovered"]),
        ("No_final_answer", totals["No_final_answer"]),
        ("Multiple_final_answer", totals["Multiple_final_answer"]),
        ("Parser_rejected", totals["Parser_rejected"]),
        (
            "Parse_error_type_counts",
            ", ".join(
                f"{name}:{parse_error_type_counts[name]}"
                for name in sorted(parse_error_type_counts)
            ),
        ),
    ]
    if repeat_exclude is not None:
        metric_rows.append(
            ("Repeat_JSON_parse_errors", totals["Repeat_JSON_parse_errors"])
        )
        metric_rows.extend(
            [
                (
                    "Repeat_exclude_original_excludes",
                    totals["Repeat_exclude_original_excludes"],
                ),
                (
                    "Repeat_exclude_flipped_to_include",
                    totals["Repeat_exclude_flipped_to_include"],
                ),
                ("Repeat_exclude_flip_threshold", repeat_exclude_flip_threshold),
            ]
        )
    metric_rows.extend(
        [
            ("Accuracy", accuracy),
            ("Precision", precision),
            ("Recall", recall),
            ("F1", f1),
            ("FNR", fnr),
            ("FPR", fpr),
        ]
    )

    with output_path.open("a", encoding="utf-8", newline="") as handle:
        handle.write("\n\n")

    metric_df = pd.DataFrame(
        [(name, "" if value is None else value) for name, value in metric_rows],
        columns=["metric", "value"],
    )
    metric_df.to_csv(output_path, index=False, mode="a")
    log("run metrics:")
    log("metric\tvalue")
    for name, value in metric_rows:
        log(f"{name}\t{'' if value is None else value}")
    if repeat_exclude is not None:
        log(
            "repeat exclude original excludes: "
            f"{totals['Repeat_exclude_original_excludes']}; "
            "flipped to include: "
            f"{totals['Repeat_exclude_flipped_to_include']} "
            f"(min include votes={repeat_exclude_flip_threshold})"
        )

    run_end_dt = datetime.now(UTC)
    runtime_seconds = time.perf_counter() - RUN_START_PERF

    final_metadata_lines = [
        "",
        "[final_run]",
        "status = completed",
        f"end_utc = {run_end_dt.isoformat()}",
        f"runtime_seconds = {runtime_seconds:.3f}",
        "",
        "[final_data]",
        f"rows_processed = {rows_processed}",
        f"total_prompt_tokens = {total_prompt_tokens}",
        f"total_output_tokens = {total_output_tokens}",
        "",
        "[metrics]",
        "# note: rows where final_answer could not be parsed are counted as "
        "final_answer=\"include\" for confusion-matrix / metrics purposes.",
    ]
    for name, value in metric_rows:
        final_metadata_lines.append(f"{name} = {'' if value is None else value}")
    if repeat_exclude is not None:
        final_metadata_lines.extend(
            [
                "",
                "[repeat_exclude_summary]",
                "original_excludes = "
                f"{totals['Repeat_exclude_original_excludes']}",
                "exclude_flipped_to_include = "
                f"{totals['Repeat_exclude_flipped_to_include']}",
                f"flip_threshold = {repeat_exclude_flip_threshold}",
            ]
        )
    metrics_tsv_columns = [
        "Strict JSON Parse Errors",
        "TN",
        "FP",
        "FN",
        "TP",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "FNR",
        "Total Runtime",
    ]
    metrics_tsv_values = [
        totals["Strict_JSON_parse_errors"],
        tn,
        fp,
        fn,
        tp,
        accuracy,
        precision,
        recall,
        f1,
        fpr,
        fnr,
        runtime_seconds,
    ]
    final_metadata_lines.extend(
        [
            "",
            "[metrics_tsv]",
            "\t".join(metrics_tsv_columns),
            "\t".join(format_report_metric(value) for value in metrics_tsv_values),
        ]
    )

    with metadata_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(final_metadata_lines) + "\n")

    log(f"wrote {rows_processed} rows + metrics to {output_path}")
    if repeats_output_path is not None:
        log(f"wrote repeat responses to {repeats_output_path}")
    log(f"wrote metadata to {metadata_path} (runtime {runtime_seconds:.3f}s)")
    raise SystemExit(0)
