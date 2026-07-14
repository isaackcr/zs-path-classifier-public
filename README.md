# zs-path-classifier

Zero-shot large language model (LLM) classification of free-text pathology reports
for **cancer reportability** — deciding whether a report should be *included*
(reportable) or *excluded* (non-reportable) under a set of registry reporting criteria.

This repository holds the inference, parsing, evaluation, profiling, and
figure-generation code accompanying the manuscript *(citation to be added)*. It runs
each report through a criteria-based prompt against an OpenAI-compatible inference
server (e.g., [vLLM](https://github.com/vllm-project/vllm)), parses the model's
structured JSON verdict, and — when gold labels are available — computes a confusion
matrix and operating-point metrics.

> **Data note.** No patient data is included in this repository. The pipeline is built
> to keep protected health information (PHI) out of its analysis artifacts (see
> [Outputs](#outputs)); you supply your own input CSV of report text. The `data/`
> directory is git-ignored.

> [!WARNING]
> **Research use only.** This repository is a research project; its software and model
> outputs are intended solely for research and evaluation. It has not been validated
> for clinical care, diagnosis, treatment, or production cancer-registry decisions and
> must not be used for those purposes. Pathology reports can contain PHI and other
> sensitive data. Send report text only to an inference service explicitly approved by
> your institution for that data and operated with appropriate security and governance.

## How it works

1. Each row's report `text` is substituted into a prompt template (via the `{{text}}`
   placeholder). The prompt enumerates **specific-inclusion (SI)**,
   **generic-inclusion (GI)**, and **exclusion (EX)** criteria and asks the model to
   return a single JSON object:
   ```json
   {
     "reasoning": "short decision summary",
     "matches": [{"id": "SI010", "text": "exact quote from report", "type": "inclusion"}],
     "final_answer": "include"
   }
   ```
2. Requests go to an OpenAI-compatible `/v1/chat/completions` endpoint, optionally with
   "thinking" enabled.
3. `final_answer` is extracted by a strict-JSON parser with a regex fallback
   (`json_response_parser.py`). Rows that cannot be parsed default to **include**,
   biasing toward recall so reportable cases are not silently dropped.
4. Optionally, rows the model excludes are re-run several times (**repeat-exclude**); if
   enough repeats vote "include", the row is flipped — a recall safeguard.
5. If the input has a `reportability_final` gold-label column, TP/TN/FP/FN and
   Accuracy/Precision/Recall/F1/FPR/FNR are computed and written alongside the
   predictions.

### Prompt criteria provenance

The inclusion and exclusion criteria in `prompts/prompt_v10.txt` were developed
according to the *SEER Program Coding and Staging Manual 2025*, which is effective
for cases diagnosed January 1, 2025 and forward. Users applying the prompt to cases
from other diagnosis years should consult the SEER manual applicable to those cases.

**Reference:** Adamo M, Groves C. (January 2025).
[*SEER Program Coding and Staging Manual 2025*](https://seer.cancer.gov/manuals/2025/SPCSM_2025_MainDoc.pdf).
National Cancer Institute, Bethesda, MD 20892.

## Repository layout

| Path | Purpose |
|------|---------|
| `src/llm_inference.py` | Main pipeline: prompt rendering, concurrent requests, parsing, repeat-exclude, metrics, and CSV/metadata output. |
| `src/json_response_parser.py` | Strict-JSON + regex parser for `final_answer` and cited criterion IDs. |
| `src/mossaic_inference.py`, `src/mossaic_utils.py` | Client for the MOSSAIC reportability service, used as a comparison baseline. |
| `src/summary.py` | Emits one tab-separated summary row (settings, metrics, runtime, GPU/CPU, token stats) from a profiled run. |
| `src/plot_fpr_fnr_journal.py` | Renders the FPR/FNR operating-point figure (PDF/PNG). |
| `profile_command.sh` | Wraps any command with GPU (`nvidia-smi`), CPU, and wall-clock profiling. |
| `prompts/prompt_v10.txt` | The reportability classification prompt and criteria. |
| `configs/example.yml` | Annotated example configuration. |

## Requirements

- Python ≥ 3.12
- An OpenAI-compatible inference server (e.g., vLLM) serving your model over HTTP.
- Python dependencies: pandas, matplotlib, orjson, pyyaml, requests (see `pyproject.toml`).

Install with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Input format

A CSV with, at minimum, a `text` column containing the report to classify. To compute
metrics, also include a `reportability_final` column with values `Reportable` or
`Non-Reportable` (mapped to `include` / `exclude` respectively).

## Usage

Configure a run via a YAML file (copy and edit `configs/example.yml`), CLI flags, or
environment variables. Precedence: **CLI flag > env var > config file > built-in default**.

```bash
uv run python src/llm_inference.py --config configs/example.yml
```

or with explicit flags:

```bash
uv run python src/llm_inference.py \
  --prompt-template prompts/prompt_v10.txt \
  --csv-file data/reports.csv \
  --server-url http://localhost:8000
```

Common options (see `configs/example.yml` for the full annotated set):
`--model-name`, `--max-new-tokens`, `--temperature`, `--top-p`, `--top-k`,
`--enable-thinking`, `--thinking-budget`, `--concurrency`, `--rows`,
`--repeat-exclude`, `--repeat-exclude-flip-threshold`.

### Outputs

For an output CSV `run.csv`, the pipeline writes:

- `run.csv` — predictions plus per-row parse diagnostics, followed by an aggregate
  metrics block.
- `run_analysis.csv` — a **PHI-free, label-agnostic** projection (numeric/derived
  columns only) for downstream analysis.
- `run.txt` — run metadata (settings and final metrics). *May include the host name and
  local paths; review before sharing.*
- `run.repeats.csv` — per-repeat responses (only with `--repeat-exclude`).
- `run_responses/` — sidecar files for responses too long for a spreadsheet cell.

### Profiling and summary

Profile a run and extract a one-line, paste-into-a-spreadsheet summary:

```bash
./profile_command.sh --log-dir logs -- \
  uv run python src/llm_inference.py --config configs/example.yml

uv run python src/summary.py --header logs/profile_logs_YYYYmmdd_HHMMSS
```

### Figure

```bash
uv run python src/plot_fpr_fnr_journal.py results.csv --output-stem fig/fpr_fnr
```

## Baseline comparison

`mossaic_inference.py` scores the same reports through a MOSSAIC reportability service
(`--mossaic-base-url`, or the `MOSSAIC_BASE_URL` environment variable) so its
predictions can be compared with the LLM under the same confusion-matrix definitions:

```bash
uv run python src/mossaic_inference.py \
  --csv-file data/reports.csv \
  --output-csv mossaic_results.csv \
  --mossaic-base-url http://localhost:PORT
```

## Citation

If you use this code, please cite the associated manuscript. *(Full citation to be added
upon publication.)*

## License

See [LICENSE](LICENSE) for the software license terms.
