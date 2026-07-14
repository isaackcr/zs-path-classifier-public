#!/usr/bin/env python3
"""Emit one tab-separated summary line for a profiled llm_inference run.

Usage:
    python src/summary.py /path/to/profile_logs_YYYYMMDD_HHMMSS
    python src/summary.py --header /path/to/profile_logs_YYYYMMDD_HHMMSS

The single argument is the --log-dir of a `profile_command.sh` run that profiled
`src/llm_inference.py`. Every value is mined from files in that directory:

  * model / thinking / repeat settings, the confusion matrix, the rate metrics,
    and the results-CSV path come from `stderr.log` -- llm_inference logs its
    settings near the top and dumps the full metric table at the very end
    ("run metrics:" followed by tab-separated NAME<TAB>VALUE lines).
  * "Percent of CPU" and the runtime come from `time_usage.txt` (/usr/bin/time -v).
  * the two GPU averages come from `gpu_usage.txt`.
  * the output-token distribution stats come from the analysis CSV's
    `output_tokens_total` column when present (repeat runs: initial response +
    every repeat) and fall back to `output_tokens` otherwise (its path is logged
    to `stderr.log`).

The value line is printed to stdout (paste it as a row in Excel). Pass --header
to also print the column header line first. Pass --clip to also copy the row to
your clipboard with tabs intact (works over SSH on terminals that support
OSC 52), so Excel spreads it across columns instead of dumping it into one cell.
Warnings go to stderr.
"""

import argparse
import base64
import csv
import math
import os
import re
import statistics
import sys
from pathlib import Path

# Which GPU memory figure to report under "avg_gpu_memory (%)".
# gpu_usage.txt exposes two:
#   "avg_gpu_memory_used_percent"            -> fraction of VRAM in use (how full)
#   "avg_gpu_memory_controller_util_percent" -> memory-bandwidth utilization
# Flip this single line to switch which one the summary reports.
GPU_MEMORY_METRIC = "avg_gpu_memory_used_percent"
GPU_COMPUTE_METRIC = "avg_gpu_compute_util_percent"

LOG_PREFIX = "[llm_inference] "

# Output-token distribution columns, mined from the analysis CSV's
# output_tokens_total column when present (repeat runs) else output_tokens.
# Generation lengths are right-skewed, so we report a center (mean +
# median), spread (sample SD), range, and a P95 tail.
OUTPUT_TOKEN_COLUMNS = [
    "Output tokens mean",
    "Output tokens median",
    "Output tokens SD",
    "Output tokens min",
    "Output tokens max",
    "Output tokens P95",
]

# Output columns, in order.
COLUMN_ORDER = [
    "model",
    "Parser rejected",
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
    "Runtime (h:mm:ss)",
    "Percent of CPU",
    "avg_gpu_compute (%)",
    "avg_gpu_memory (%)",
    "Initial Thinking",
    "Repeats",
    "Repeat Thinking",
    "Original Exclude",
    "Flipped Exclude",
    *OUTPUT_TOKEN_COLUMNS,
    "Results File",
]


def warn(message: str) -> None:
    print(f"[summary] {message}", file=sys.stderr)


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def resolve_log_dir(arg: str) -> Path:
    """Accept either the profile_logs_* dir itself or a parent that contains some.

    profile_command.sh creates ``<--log-dir>/profile_logs_<timestamp>``; if the
    given path is that parent, pick the most recent profile_logs_* child.
    """
    path = Path(arg).expanduser()
    if not path.is_dir():
        sys.exit(f"[summary] not a directory: {path}")
    if (path / "stderr.log").exists() or (path / "time_usage.txt").exists():
        return path
    children = sorted(p for p in path.glob("profile_logs_*") if p.is_dir())
    if children:
        chosen = children[-1]
        warn(f"using most recent profiling subdir: {chosen.name}")
        return chosen
    warn(f"no profiling files or profile_logs_* subdir found under {path}; using as-is")
    return path


def parse_stderr(log_dir: Path) -> tuple[dict[str, str], dict[str, str], str, str]:
    """Mine settings, metrics, and output-file paths from stderr.log.

    Returns (settings, metrics, results_file, analysis_csv). `settings` keys:
    model, initial_thinking, repeat_thinking, repeats. `metrics` is the
    NAME->VALUE table from the closing "run metrics:" block.
    """
    settings: dict[str, str] = {}
    metrics: dict[str, str] = {}
    results_file = ""
    analysis_csv = ""

    text = read_text(log_dir / "stderr.log")
    if text is None:
        warn(f"stderr.log not found in {log_dir}; most fields will be blank")
        return settings, metrics, results_file, analysis_csv

    # Strip the per-line "[llm_inference] " prefix so messages match cleanly.
    msgs = [
        line[len(LOG_PREFIX):] if line.startswith(LOG_PREFIX) else line
        for line in text.splitlines()
    ]

    # Settings logged once near the top; last occurrence wins (in case a log was
    # appended to across runs). Order matters: the more specific "repeat exclude
    # thinking:" must be tested before the "repeat exclude:" prefix.
    for msg in msgs:
        if msg.startswith("using model: "):
            settings["model"] = msg[len("using model: "):].strip()
        elif msg.startswith("enable thinking: "):
            settings["initial_thinking"] = msg[len("enable thinking: "):].strip()
        elif msg.startswith("repeat exclude thinking: "):
            settings["repeat_thinking"] = msg[len("repeat exclude thinking: "):].strip()
        elif msg.startswith("repeat exclude: "):
            settings["repeats"] = msg[len("repeat exclude: "):].strip()
        elif msg.startswith("writing output csv to: "):
            results_file = msg[len("writing output csv to: "):].strip()
        elif msg.startswith("writing PHI-free analysis csv to: "):
            analysis_csv = msg[len("writing PHI-free analysis csv to: "):].strip()

    # Metric table: anchor on the last "run metrics:" line, then read the
    # NAME<TAB>VALUE rows that follow (a "metric<TAB>value" header sits first; it
    # and any trailing non-tab lines are harmless).
    start = None
    for i, msg in enumerate(msgs):
        if msg.strip() == "run metrics:":
            start = i
    if start is None:
        warn("no 'run metrics:' block in stderr.log; the run may not have finished")
    else:
        for msg in msgs[start + 1:]:
            if "\t" in msg:
                name, _, value = msg.partition("\t")
                metrics[name.strip()] = value.strip()

    return settings, metrics, results_file, analysis_csv


def parse_time_usage(log_dir: Path) -> tuple[str, str]:
    """Return (percent_of_cpu, elapsed_wall_clock) from `/usr/bin/time -v` output."""
    text = read_text(log_dir / "time_usage.txt")
    if text is None:
        warn(f"time_usage.txt not found in {log_dir}")
        return "", ""
    cpu_percent = ""
    elapsed = ""
    for line in text.splitlines():
        stripped = line.strip()
        # Split on the last ": " (colon-space): the elapsed label embeds colons
        # in its "(h:mm:ss or m:ss)" hint, and the value itself contains colons,
        # but the only ": " is the one separating label from value.
        if stripped.startswith("Percent of CPU this job got:"):
            cpu_percent = stripped.rsplit(": ", 1)[-1].strip().rstrip("%").strip()
        elif stripped.startswith("Elapsed (wall clock) time"):
            elapsed = stripped.rsplit(": ", 1)[-1].strip()
    return cpu_percent, elapsed


def seconds_to_hms(total_seconds: float) -> str:
    total = max(0, int(round(total_seconds)))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def elapsed_to_hms(elapsed: str) -> str:
    """Normalize a `time` elapsed value (h:mm:ss or m:ss[.frac]) to H:MM:SS."""
    if not elapsed:
        return ""
    parts = elapsed.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return elapsed
    if len(nums) == 3:
        hours, minutes, seconds = nums
    elif len(nums) == 2:
        hours, minutes, seconds = 0.0, nums[0], nums[1]
    elif len(nums) == 1:
        hours, minutes, seconds = 0.0, 0.0, nums[0]
    else:
        return elapsed
    return seconds_to_hms(hours * 3600 + minutes * 60 + seconds)


def gpu_metric_average(log_dir: Path, key: str) -> str:
    """Average a per-GPU value from gpu_usage.txt across all GPU sections."""
    text = read_text(log_dir / "gpu_usage.txt")
    if text is None:
        return gpu_metric_from_csv(log_dir, key)
    prefix = key + ":"
    values: list[float] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            try:
                values.append(float(stripped.split(":", 1)[1].strip()))
            except ValueError:
                pass
    if not values:
        return ""
    return f"{sum(values) / len(values):.2f}"


def gpu_metric_from_csv(log_dir: Path, key: str) -> str:
    """Fallback: aggregate from gpu_usage.csv when the .txt summary is absent.

    profile_command.sh skips the GPU summary when the profiled command exits
    non-zero. Aggregates across all rows; exact for a single GPU.
    Columns: timestamp,index,compute_util,memory_controller_util,mem_used_mb,
    mem_total_mb,power_watts.
    """
    text = read_text(log_dir / "gpu_usage.csv")
    if text is None:
        warn(f"gpu_usage.txt and gpu_usage.csv both absent in {log_dir}")
        return ""
    compute, mem_ctrl, mem_used, mem_total = [], [], [], []
    for line in text.splitlines()[1:]:  # skip header
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 7:
            continue
        try:
            compute.append(float(fields[2]))
            mem_ctrl.append(float(fields[3]))
            mem_used.append(float(fields[4]))
            mem_total.append(float(fields[5]))
        except ValueError:
            continue
    if not compute:
        return ""
    if key == GPU_COMPUTE_METRIC:
        return f"{sum(compute) / len(compute):.2f}"
    if key == GPU_MEMORY_METRIC:  # used / total as a percentage
        total = sum(mem_total)
        return f"{100 * sum(mem_used) / total:.2f}" if total > 0 else ""
    return f"{sum(mem_ctrl) / len(mem_ctrl):.2f}"  # memory-controller utilization


def percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (numpy's default 'linear'/type-7 method)."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[int(rank)])
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low)


def output_token_stats(analysis_csv: str) -> dict[str, str]:
    """Distribution stats for the analysis CSV's per-row output-token count.

    Prefers the ``output_tokens_total`` column (initial response + every repeat)
    when present -- that is the full generation volume per row for a repeat run --
    and falls back to ``output_tokens`` (initial response only) otherwise.
    Blank/non-numeric cells (e.g. recoverable-error rows) are skipped. Returns
    every OUTPUT_TOKEN_COLUMNS key blank when the file or column is unavailable.
    """
    blank = {col: "" for col in OUTPUT_TOKEN_COLUMNS}
    if not analysis_csv:
        warn("no analysis CSV path in stderr.log; output-token stats blank")
        return blank
    path = Path(analysis_csv).expanduser()
    if not path.is_file():
        warn(f"analysis CSV not found: {path}; output-token stats blank")
        return blank

    values: list[int] = []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            # Prefer the repeat-inclusive total; fall back to the initial count.
            if "output_tokens_total" in fieldnames:
                column = "output_tokens_total"
            elif "output_tokens" in fieldnames:
                column = "output_tokens"
            else:
                warn(
                    f"no output_tokens_total/output_tokens column in {path.name}; "
                    "stats blank"
                )
                return blank
            for record in reader:
                raw = (record.get(column) or "").strip()
                if not raw:
                    continue
                try:
                    values.append(int(float(raw)))
                except ValueError:
                    continue
    except OSError as exc:
        warn(f"could not read {path}: {exc}; output-token stats blank")
        return blank

    if not values:
        warn(f"no numeric {column} values in {path.name}; stats blank")
        return blank

    values.sort()
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {
        "Output tokens mean": f"{statistics.fmean(values):.1f}",
        "Output tokens median": f"{statistics.median(values):.0f}",
        "Output tokens SD": f"{sd:.1f}",
        "Output tokens min": str(values[0]),
        "Output tokens max": str(values[-1]),
        "Output tokens P95": f"{percentile(values, 95):.0f}",
    }


def parser_rejected_count(analysis_csv: str) -> int | None:
    """Count analysis-CSV rows the parser rejected (parse_method == "none").

    Mirrors the live Parser_rejected metric exactly -- the no-answer,
    multiple-answer, and invalid-answer cases all carry parse_method "none". Used
    only as a fallback for runs whose stderr.log predates that metric. Returns
    None when the file or column is unavailable, so the column stays blank rather
    than showing a misleading 0.
    """
    if not analysis_csv:
        return None
    path = Path(analysis_csv).expanduser()
    if not path.is_file():
        return None
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "parse_method" not in (reader.fieldnames or []):
                return None
            return sum(
                1
                for record in reader
                if (record.get("parse_method") or "").strip() == "none"
            )
    except OSError:
        return None


def build_row(log_dir: Path) -> dict[str, str]:
    settings, metrics, results_file, analysis_csv = parse_stderr(log_dir)
    # Fall back to the conventional sibling name if the path wasn't logged.
    if not analysis_csv and results_file:
        rf = Path(results_file)
        analysis_csv = str(rf.with_name(f"{rf.stem}_analysis.csv"))

    cpu_percent, elapsed = parse_time_usage(log_dir)
    runtime = elapsed_to_hms(elapsed)
    if not runtime:
        # Fall back to the runtime llm_inference logs at the end of stderr.log.
        stderr_text = read_text(log_dir / "stderr.log") or ""
        match = re.search(r"\(runtime ([\d.]+)s\)", stderr_text)
        if match:
            runtime = seconds_to_hms(float(match.group(1)))

    repeats_raw = settings.get("repeats", "")
    repeats = "" if repeats_raw in ("", "disabled") else repeats_raw

    token_stats = output_token_stats(analysis_csv)

    # "Parser rejected": responses where neither strict JSON parsing nor the regex
    # fallback yielded exactly one final-label value (so the row defaulted to
    # "include"). Prefer the run's Parser_rejected metric; for runs predating it,
    # count parse_method == "none" rows straight from the analysis CSV -- exact,
    # since that is the metric's own definition.
    parser_rejected = metrics.get("Parser_rejected", "")
    if parser_rejected == "":
        csv_count = parser_rejected_count(analysis_csv)
        parser_rejected = "" if csv_count is None else str(csv_count)

    return {
        "model": settings.get("model", ""),
        "Parser rejected": parser_rejected,
        "TN": metrics.get("TN", ""),
        "FP": metrics.get("FP", ""),
        "FN": metrics.get("FN", ""),
        "TP": metrics.get("TP", ""),
        "Accuracy": metrics.get("Accuracy", ""),
        "Precision": metrics.get("Precision", ""),
        "Recall": metrics.get("Recall", ""),
        "F1": metrics.get("F1", ""),
        "FPR": metrics.get("FPR", ""),
        "FNR": metrics.get("FNR", ""),
        "Runtime (h:mm:ss)": runtime,
        "Percent of CPU": cpu_percent,
        "avg_gpu_compute (%)": gpu_metric_average(log_dir, GPU_COMPUTE_METRIC),
        "avg_gpu_memory (%)": gpu_metric_average(log_dir, GPU_MEMORY_METRIC),
        "Initial Thinking": settings.get("initial_thinking", ""),
        "Repeats": repeats,
        "Repeat Thinking": settings.get("repeat_thinking", ""),
        "Original Exclude": metrics.get("Repeat_exclude_original_excludes", ""),
        "Flipped Exclude": metrics.get("Repeat_exclude_flipped_to_include", ""),
        **token_stats,
        "Results File": results_file,
    }


def copy_to_clipboard(text: str) -> None:
    """Copy `text` to the system clipboard via the OSC 52 terminal escape.

    OSC 52 lets a program set the clipboard of the terminal it's attached to, so
    this reaches the *local* clipboard even across SSH -- unlike pbcopy/xsel,
    which only touch the machine they run on. The escape is written to the
    controlling terminal (/dev/tty) so it still works when stdout is redirected
    or piped. Needs a terminal that honors OSC 52 (iTerm2, kitty, wezterm,
    Windows Terminal, ...); macOS Terminal.app does not -- use --header into a
    .tsv file there instead.
    """
    payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
    sequence = f"\033]52;c;{payload}\a"
    if os.environ.get("TMUX"):
        # tmux passthrough: double every ESC and wrap in a DCS envelope.
        sequence = "\033Ptmux;" + sequence.replace("\033", "\033\033") + "\033\\"
    try:
        with open("/dev/tty", "w", encoding="ascii") as tty:
            tty.write(sequence)
            tty.flush()
    except OSError:
        sys.stderr.write(sequence)
        sys.stderr.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log_dir", help="profile_command.sh --log-dir for the run")
    parser.add_argument("--header", action="store_true", help="print the column header line first")
    parser.add_argument(
        "--clip",
        action="store_true",
        help="also copy the row to the clipboard with tabs intact (OSC 52; works over SSH)",
    )
    parsed = parser.parse_args()

    log_dir = resolve_log_dir(parsed.log_dir)
    row = build_row(log_dir)

    lines = [] if not parsed.header else ["\t".join(COLUMN_ORDER)]
    lines.append("\t".join(row[col] for col in COLUMN_ORDER))
    output = "\n".join(lines)

    print(output)
    if parsed.clip:
        copy_to_clipboard(output)
        warn("copied row to clipboard (OSC 52)")


if __name__ == "__main__":
    main()
