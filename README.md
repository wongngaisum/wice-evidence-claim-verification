# Evidence Access and Claim Verification with Instruction-Tuned Language Models on WiCE

**Repository:** [https://github.com/wongngaisum/wice-evidence-claim-verification](https://github.com/wongngaisum/wice-evidence-claim-verification)

This GitHub tree includes **frozen experiment outputs** (`results/`, ~540 MB on disk in a full checkout) alongside code, configs, and prompts.

## Quick start

Full walkthrough: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

```bash
git clone https://github.com/wongngaisum/wice-evidence-claim-verification.git
cd wice-evidence-claim-verification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-scores.txt
python reproduce.py scores
```

`reproduce.py scores` recomputes metrics from the checked-in predictions (v2 local MLX + v3 API). No GPU, API key, or model weights are required for that step.

To re-run inference from scratch (WiCE download, MLX on Apple Silicon, or OpenRouter API), follow Path 2–3 below and [`docs/REPRODUCE.md`](docs/REPRODUCE.md); new runs may differ slightly from the frozen study.

**Python 3.12+** recommended.

---

This repository supports the **WiCE** fact-verification benchmark: given a Wikipedia-derived claim and retrieved source evidence, instruction-tuned language models must judge whether the claim is supported, partially supported, or not supported. The code bundles a **local MLX multi-model study** (five open-weight families, shared prompting, plurality voting) and a **complementary API study** (evidence policies, hierarchical decomposition, confirmation checks, and exploratory baselines). Use it to audit saved predictions, recompute metrics, or—when models and keys are available—re-run inference under the frozen configurations.

**Project write-up (PDF):** [main.pdf](main.pdf).

The repository packages two frozen studies:

| Study | Directory | Role |
|-------|-----------|------|
| **Local MLX** | `outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/` | Five local model families, plurality voting, prompt ablations |
| **API verification** | `work/mlx_v3_20261124/studies/mlx_v3_20261124/` | OpenRouter pipelines (P/H/L/C/D2H, J-series, confirmation, B0) |

Directory names (`mlx_v2_20261109`, `mlx_v3_20261124`) are part of cache keys and configs; do not rename them.

## What this repository contains

- Scripts, prompts, frozen study inputs, and shared code under `outputs/CS388_FactVerification_Project/` and `work/`.
- Saved experiment outputs under each study’s `results/` (or obtain them as described in Path 1).
- Model checkpoints and embeddings are fetched with `13_public_data.py` and `00_models.py` when you run inference or retrieval (Path 2).

## Workflow overview

```mermaid
flowchart TD
  A[Clone repository] --> B{Goal?}
  B -->|Recompute metrics from saved runs| C[Install score deps]
  C --> D{Study results present?}
  D -->|No| E[Obtain results bundle or re-run inference]
  D -->|Yes| F["python reproduce.py scores"]
  F --> G[Metrics under studies/*/results/metrics and mlx_v3_research_extension/results/]
  B -->|Re-run local MLX inference| H[Full mlx v2 env + Apple Silicon]
  H --> I[13_public_data.py → 00_models.py]
  I --> J[Link BGE for mlx_v3 if needed]
  J --> K[03_smoke.py → 06_execute.py]
  B -->|Re-run API calls| L[OPEN_ROUTER_API_KEY + RUNBOOK]
  L --> M[Study scripts under mlx_v3 .../scripts/]
  B -->|Extra J9/J10 tables| N[work/mlx_v3_research_extension/scripts/evaluate_j*.py]
```

## Folder guide

- `reproduce.py` — single entry for **offline scoring** (`scores`).
- `outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/` — local study code, configs, and `results/`.
- `outputs/CS388_FactVerification_Project/src/` — retrieval, data utilities, evaluation helpers.
- `outputs/CS388_FactVerification_Project/data/raw/` — pinned WiCE Train/Dev JSONL (or download via script).
- `work/mlx_v3_20261124/studies/mlx_v3_20261124/` — API study; see `docs/RUNBOOK.md`.
- `work/mlx_v3_research_extension/` — offline J-series and extension analyses.

## Path 1 — Offline scoring (recommended first step)

Use this when saved predictions are already on disk. **No GPU, no API key, no model weights.**

### 1. Python environment

Use the project virtual environment and `requirements-scores.txt` (see **Quick start**). For local/API **inference**, use `outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/configs/requirements.lock.txt` instead.

### 2. Required inputs on disk

| Path | Used for |
|------|----------|
| `outputs/.../mlx_v2_20261109/results/raw/*.jsonl` | Local study `05_analyze.py` |
| `work/.../mlx_v3_20261124/results/raw/*_canonical.jsonl` | API Dev summaries |
| `work/.../mlx_v3_20261124/results/confirmation200/*_canonical.jsonl` | Confirmation and thinking-off |
| `work/.../mlx_v3_20261124/results/cache/parent_verify/` | B0 cost/usage (`21_evaluate_closed_book.py`) and per-parent token stats (`22_summarize_parent_token_usage.py`) |

If `results/` was not in the Git clone, unzip or copy the results bundle into the same paths, then run:

```bash
python reproduce.py scores
```

This runs, in order:

1. `mlx_v2_20261109/scripts/05_analyze.py --final`
2. `mlx_v3_20261124/scripts/12_summarize_all_conditions.py`
3. `17_evaluate_confirmation.py`
4. `19_evaluate_thinking_off.py`
5. `21_evaluate_closed_book.py` (fails without B0-related `parent_verify` cache entries; other steps still work if you run scripts individually)
6. `22_summarize_parent_token_usage.py` (needs `parent_verify` caches for the requested conditions; writes `parent_verify_token_usage.json`)

Outputs land in each study’s `results/metrics/` (and confirmation JSON under `results/confirmation200/`).

### 3. Optional extension analyses

From the repo root, with the same score dependencies plus any extra imports those scripts need:

```bash
python work/mlx_v3_research_extension/scripts/evaluate_j_series.py
python work/mlx_v3_research_extension/scripts/evaluate_j_extensions.py
python work/mlx_v3_research_extension/scripts/evaluate_j9.py
python work/mlx_v3_research_extension/scripts/evaluate_j10.py
```

J9/J10 read `results/raw/` and parts of `results/cache/decomposition/`; they do not recreate API caches from `raw` alone.

## Path 2 — Download data and models

**Not required for Path 1.** Required to rebuild retrieval embeddings or run MLX/API runners.

### WiCE raw data + BGE embedding

```bash
pip install huggingface_hub
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/13_public_data.py
```

This creates:

- `outputs/CS388_FactVerification_Project/data/raw/*.jsonl` (if missing)
- `outputs/CS388_FactVerification_Project/models/bge/`
- `outputs/CS388_FactVerification_Project/models/bge_revision.txt`

### Shared BGE path for the API study

MLX v3 resolves embeddings at `work/mlx_v3_20261124/models/bge`. After Path 2 step above, point it at the download:

```bash
mkdir -p work/mlx_v3_20261124/models
cp outputs/CS388_FactVerification_Project/models/bge_revision.txt work/mlx_v3_20261124/models/
ln -sf ../../../outputs/CS388_FactVerification_Project/models/bge work/mlx_v3_20261124/models/bge
```

### Local LLM checkpoints (MLX)

Apple Silicon + Metal. Install the lockfile environment, then:

```bash
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/00_models.py
```

Downloads pinned Hugging Face checkpoints into `outputs/CS388_FactVerification_Project/models/mlx_v2/`. Revisions and licenses: `studies/mlx_v2_20261109/docs/model_repository_audit.json`.

### Fresh local inference (destructive if careless)

Use a working copy or move aside existing `results/raw` and `results/cache` for conditions you intend to re-run; runners reuse caches otherwise. Typical sequence:

```bash
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/03_smoke.py
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/06_execute.py
```

Keep the supplied split manifest and prepared inputs; do not regenerate the historical holdout audit without the original out-of-package experiments.

## Path 3 — Re-run API inference

Set `OPEN_ROUTER_API_KEY` in the environment or a `.env` file at the **repository root**. Calls are billable. Workers and condition order: `work/mlx_v3_20261124/studies/mlx_v3_20261124/docs/RUNBOOK.md`.

Examples (confirmation and exploratory baselines):

```bash
python work/mlx_v3_20261124/studies/mlx_v3_20261124/scripts/16_run_confirmation.py
python work/mlx_v3_20261124/studies/mlx_v3_20261124/scripts/18_thinking_off.py
python work/mlx_v3_20261124/studies/mlx_v3_20261124/scripts/20_run_closed_book.py --scope dev349 --workers 8
python work/mlx_v3_20261124/studies/mlx_v3_20261124/scripts/20_run_closed_book.py --scope confirmation200 --workers 8
```

Re-running API jobs rebuilds `results/cache/`; outputs are not guaranteed byte-identical to the frozen study.

## Provenance and limits

Studies share frozen Dev retrieval rankings and a split manifest with deliberate exclusions. Logs and caches may contain historical absolute paths.

The thinking-off ablation is exploratory. One confirmation L1 arm lost its raw response; usage is reconstructed from the canonical verdict—see API study metrics.

Baseline **B0** (zero evidence) was added after evidence results were known; it is exploratory. Failed API verdicts remain abstentions.

Offline scoring was validated on the frozen outputs. Re-downloaded models or live API versions can change any newly executed runs.