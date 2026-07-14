import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from mossaic_utils import get_mossaic_batch_results

CSV_READ_KWARGS = {
    "dtype": str,
    "keep_default_na": False,
    "na_filter": False,
    "compression": "infer",
}


def log(message: str) -> None:
    print(f"[mossaic_inference] {message}", file=sys.stderr, flush=True)


def open_output_csv(output_csv: Path):
    if output_csv.name.endswith(".gz"):
        return gzip.open(output_csv, "wt", newline="")
    return output_csv.open("w", newline="")


def format_duration(seconds: float) -> str:
    rounded = max(0, int(round(seconds)))
    minutes, secs = divmod(rounded, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def format_response(response) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    return json.dumps(response, separators=(",", ":"))


def prediction_fields(response) -> tuple[str, str]:
    if not isinstance(response, dict):
        return "", ""
    results = response.get("results")
    if not isinstance(results, list) or not results:
        return "", ""
    first_result = results[0]
    if not isinstance(first_result, dict):
        return "", ""
    prediction = first_result.get("prediction")
    probability = first_result.get("probability")
    return (
        "" if prediction is None else str(prediction),
        "" if probability is None else str(probability),
    )


def response_items(payload, batch_ids: list[str]) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "predictions", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if all(batch_id in payload for batch_id in batch_ids):
            return [payload[batch_id] for batch_id in batch_ids]
    return [payload]


def add_confusion_fields(row: dict[str, str], totals: dict[str, int]) -> None:
    label = row.get("reportability_final") or ""
    prediction = (row.get("prediction") or "").lower()
    tp = 1 if prediction == "reportable" and label == "Reportable" else 0
    tn = 1 if prediction == "non-reportable" and label == "Non-Reportable" else 0
    fp = 1 if prediction == "reportable" and label == "Non-Reportable" else 0
    fn = 1 if prediction == "non-reportable" and label == "Reportable" else 0
    row["TP"] = tp
    row["TN"] = tn
    row["FP"] = fp
    row["FN"] = fn
    totals["TP"] += tp
    totals["TN"] += tn
    totals["FP"] += fp
    totals["FN"] += fn


def flush_batch(
    batch_rows: list[dict[str, str]],
    batch_requests: list[tuple[str, str]],
    mossaic_base_url: str,
    output_file,
    output_fields: list[str],
    write_header: bool,
    has_reportability: bool,
    totals: dict[str, int],
    rows_written: int,
    total_rows: int,
    start_time: float,
) -> tuple[bool, int]:
    if not batch_rows:
        return write_header, rows_written

    payload = get_mossaic_batch_results(mossaic_base_url, batch_requests)
    items = response_items(payload, [record_id for record_id, _ in batch_requests])
    if len(items) != len(batch_rows):
        raise SystemExit(
            f"MOSSAIC returned {len(items)} responses for {len(batch_rows)} rows"
        )

    output_rows = []
    for row, item in zip(batch_rows, items, strict=True):
        row["llm_response"] = format_response(item)
        row["prediction"], row["probability"] = prediction_fields(item)
        if has_reportability:
            add_confusion_fields(row, totals)
        output_rows.append(row)

    pd.DataFrame(output_rows, columns=output_fields).to_csv(
        output_file,
        index=False,
        header=write_header,
        mode="a" if not write_header else "w",
        lineterminator="\n",
    )
    output_file.flush()
    rows_written += len(output_rows)
    elapsed = time.perf_counter() - start_time
    if rows_written and total_rows:
        remaining_seconds = elapsed * (total_rows - rows_written) / rows_written
        eta = format_duration(remaining_seconds)
    else:
        eta = "n/a"
    log(
        f"wrote {len(output_rows)} rows "
        f"({rows_written}/{total_rows}); "
        f"elapsed={format_duration(elapsed)} eta={eta}"
    )
    return False, rows_written


def metric_rows(totals: dict[str, int]) -> list[tuple[str, int | float | None]]:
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
    return [
        ("TP", tp),
        ("TN", tn),
        ("FP", fp),
        ("FN", fn),
        ("Accuracy", accuracy),
        ("Precision", precision),
        ("Recall", recall),
        ("F1", f1),
        ("FNR", fnr),
        ("FPR", fpr),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-file", required=True)
    parser.add_argument("--mossaic-base-url")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--id-column", default="global_id")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--chunksize", type=int, default=10_000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.chunksize < 1:
        parser.error("--chunksize must be >= 1")
    if args.mossaic_base_url is None:
        args.mossaic_base_url = os.environ.get("MOSSAIC_BASE_URL")
    if not args.mossaic_base_url:
        parser.error("set --mossaic-base-url or MOSSAIC_BASE_URL")
    return args


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv_file)
    output_path = Path(args.output_csv)
    mossaic_base_url = args.mossaic_base_url.rstrip("/")

    if not csv_path.is_file():
        raise SystemExit(f"File not found: {csv_path}")

    header = pd.read_csv(csv_path, nrows=0, **CSV_READ_KWARGS)
    original_fields = list(header.columns)
    missing = [
        field
        for field in (args.id_column, args.text_column)
        if field not in original_fields
    ]
    if missing:
        raise SystemExit(f"{csv_path} is missing required fields: {', '.join(missing)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_fields = original_fields + ["llm_response", "prediction", "probability"]
    has_reportability = "reportability_final" in original_fields
    if has_reportability:
        output_fields.extend(["TP", "TN", "FP", "FN"])
    totals = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    write_header = True
    input_row_count = sum(
        len(chunk)
        for chunk in pd.read_csv(csv_path, chunksize=args.chunksize, **CSV_READ_KWARGS)
    )
    rows_seen = 0
    rows_written = 0
    start_time = time.perf_counter()
    batch_rows: list[dict[str, str]] = []
    batch_requests: list[tuple[str, str]] = []

    log(f"using csv file: {csv_path}")
    log(f"writing output csv to: {output_path}")

    with open_output_csv(output_path) as output_file:
        reader = pd.read_csv(csv_path, chunksize=args.chunksize, **CSV_READ_KWARGS)
        for chunk in reader:
            for row in chunk.to_dict(orient="records"):
                rows_seen += 1
                record_id = row[args.id_column] or str(rows_seen)
                text_value = row[args.text_column]
                batch_rows.append(row)
                batch_requests.append((record_id, text_value))

                if len(batch_rows) == args.batch_size:
                    write_header, rows_written = flush_batch(
                        batch_rows,
                        batch_requests,
                        mossaic_base_url,
                        output_file,
                        output_fields,
                        write_header,
                        has_reportability,
                        totals,
                        rows_written,
                        input_row_count,
                        start_time,
                    )
                    batch_rows = []
                    batch_requests = []

        write_header, rows_written = flush_batch(
            batch_rows,
            batch_requests,
            mossaic_base_url,
            output_file,
            output_fields,
            write_header,
            has_reportability,
            totals,
            rows_written,
            input_row_count,
            start_time,
        )
        if write_header:
            pd.DataFrame([], columns=output_fields).to_csv(
                output_file,
                index=False,
                lineterminator="\n",
            )
            output_file.flush()
        output_file.write("\n\n")
        metrics = metric_rows(totals)
        pd.DataFrame(
            [(name, "" if value is None else value) for name, value in metrics],
            columns=["metric", "value"],
        ).to_csv(output_file, index=False, lineterminator="\n")
        output_file.flush()

    log("run metrics:")
    log("metric\tvalue")
    for name, value in metric_rows(totals):
        log(f"{name}\t{'' if value is None else value}")
    log(f"processed {rows_seen} rows")


if __name__ == "__main__":
    main()
