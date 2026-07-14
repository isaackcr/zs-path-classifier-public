"""JSON / final-answer parser for the reportability classifier."""

from dataclasses import dataclass
import re
from typing import Any

import orjson


FINAL_ANSWER_RE = re.compile(r'"final_answer"\s*:\s*"(include|exclude)"', re.IGNORECASE)
MATCH_ID_RE = re.compile(r'"id"\s*:\s*"((?:EX|SI|GI)\d{3})"', re.IGNORECASE)
WORD_RE = re.compile(r"\S+")
REASONING_FIELD_RE = re.compile(
    r'"reasoning"\s*:\s*"(.*?)(?:",\s*"(?:matches|final_answer)"\s*:|"\s*})',
    re.DOTALL,
)
REASONING_TRACE_MARKER_RE = re.compile(
    r"(?im)(^\s*(?:step\s*\d+|[0-9]+[.)])\b|"
    r"step[- ]by[- ]step|criteria[- ]by[- ]criteria|chain of thought|"
    r"let'?s think|we need to|i need to)"
)


@dataclass(frozen=True)
class ParsedResponse:
    final_answer: str
    match_ids: set[str]
    strict_json_ok: bool
    parse_method: str
    parse_error_type: str
    parse_error: str
    parsed_json: dict[str, Any] | None
    final_answer_count: int


def _parse_error_type(message: str) -> str:
    lowered = message.lower()
    if "invalid escaped character" in lowered:
        return "invalid_escape"
    if "control character" in lowered:
        return "raw_control_character"
    if "unexpected end of data" in lowered or "eof while parsing" in lowered:
        return "truncated_json"
    if "unexpected character" in lowered or "expected `,` or `}`" in lowered:
        return "unescaped_quote"
    return "other"


def _match_ids_from_parsed(parsed: dict[str, Any]) -> set[str]:
    matches = parsed.get("matches")
    if not isinstance(matches, list):
        return set()
    ids = set()
    for match in matches:
        if not isinstance(match, dict):
            continue
        value = str(match.get("id") or "").strip().upper()
        if re.fullmatch(r"(?:EX|SI|GI)\d{3}", value):
            ids.add(value)
    return ids


def _regex_match_ids(text: str) -> set[str]:
    return {match.group(1).upper() for match in MATCH_ID_RE.finditer(text)}


def reasoning_text(parsed_json: dict[str, Any] | None) -> str:
    if not isinstance(parsed_json, dict):
        return ""
    value = parsed_json.get("reasoning")
    return value.strip() if isinstance(value, str) else ""


def reasoning_text_from_response(text: str, parsed_json: dict[str, Any] | None = None) -> str:
    parsed_reasoning = reasoning_text(parsed_json)
    if parsed_reasoning:
        return parsed_reasoning
    match = REASONING_FIELD_RE.search(text)
    return match.group(1).strip() if match else ""


def reasoning_word_count(parsed_json: dict[str, Any] | None) -> int:
    text = reasoning_text(parsed_json)
    return len(WORD_RE.findall(text)) if text else 0


def reasoning_word_count_from_response(text: str, parsed_json: dict[str, Any] | None = None) -> int:
    reasoning = reasoning_text_from_response(text, parsed_json)
    return len(WORD_RE.findall(reasoning)) if reasoning else 0


def reasoning_has_trace_marker(parsed_json: dict[str, Any] | None) -> bool:
    text = reasoning_text(parsed_json)
    return bool(text and REASONING_TRACE_MARKER_RE.search(text))


def reasoning_response_has_trace_marker(text: str, parsed_json: dict[str, Any] | None = None) -> bool:
    reasoning = reasoning_text_from_response(text, parsed_json)
    return bool(reasoning and REASONING_TRACE_MARKER_RE.search(reasoning))


def parse_response_source(text: str, source_label: str = "response") -> ParsedResponse:
    parse_source = text.strip()
    final_answer_matches = list(FINAL_ANSWER_RE.finditer(parse_source))
    final_answer_count = len(final_answer_matches)
    first_brace = parse_source.find("{")
    last_brace = parse_source.rfind("}")
    json_candidate = ""
    strict_error = ""
    strict_error_type = "no_json_object"
    strict_json_ok = False
    parsed_json = None

    if first_brace != -1 and last_brace != -1 and last_brace >= first_brace:
        json_candidate = parse_source[first_brace : last_brace + 1]
        try:
            parsed = orjson.loads(json_candidate)
            if isinstance(parsed, dict):
                strict_json_ok = True
                parsed_json = parsed
            else:
                strict_error = f"parsed JSON from {source_label} is not an object"
                strict_error_type = "non_object_json"
        except orjson.JSONDecodeError as exc:
            strict_error = f"{source_label}: {exc}"
            strict_error_type = _parse_error_type(str(exc))
    else:
        strict_error = f"no JSON object found in {source_label}"

    if final_answer_count > 1:
        return ParsedResponse(
            final_answer="",
            match_ids=_regex_match_ids(parse_source),
            strict_json_ok=strict_json_ok,
            parse_method="none",
            parse_error_type="multiple_final_answer",
            parse_error="multiple final_answer fields found",
            parsed_json=parsed_json,
            final_answer_count=final_answer_count,
        )

    if strict_json_ok and parsed_json is not None:
        answer = parsed_json.get("final_answer")
        if answer in {"include", "exclude"} and final_answer_count == 1:
            return ParsedResponse(
                final_answer=answer,
                match_ids=_match_ids_from_parsed(parsed_json),
                strict_json_ok=True,
                parse_method="strict",
                parse_error_type="strict",
                parse_error="",
                parsed_json=parsed_json,
                final_answer_count=final_answer_count,
            )
        error_type = "missing_final_answer" if final_answer_count == 0 else "invalid_final_answer"
        return ParsedResponse(
            final_answer="",
            match_ids=_match_ids_from_parsed(parsed_json),
            strict_json_ok=True,
            parse_method="none",
            parse_error_type=error_type,
            parse_error=f"invalid final_answer: {answer!r}",
            parsed_json=parsed_json,
            final_answer_count=final_answer_count,
        )

    if final_answer_count == 1:
        answer = final_answer_matches[0].group(1).lower()
        return ParsedResponse(
            final_answer=answer,
            match_ids=_regex_match_ids(parse_source),
            strict_json_ok=False,
            parse_method="regex",
            parse_error_type=strict_error_type,
            parse_error=strict_error,
            parsed_json=None,
            final_answer_count=final_answer_count,
        )

    return ParsedResponse(
        final_answer="",
        match_ids=_regex_match_ids(parse_source),
        strict_json_ok=False,
        parse_method="none",
        parse_error_type=strict_error_type,
        parse_error=strict_error,
        parsed_json=None,
        final_answer_count=final_answer_count,
    )
