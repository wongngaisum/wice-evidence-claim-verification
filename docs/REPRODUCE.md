# Reproducing paper metrics

Approximate on-disk sizes for frozen outputs (excluding model weights and WiCE raw JSONL):

| Path | Size (approx.) |
|------|----------------|
| `outputs/.../mlx_v2_20261109/results/raw/` | 36 MB |
| `outputs/.../mlx_v2_20261109/results/cache/` | 222 MB |
| `work/.../mlx_v3_20261124/results/raw/` | 103 MB |
| `work/.../mlx_v3_20261124/results/confirmation200/` | 1.4 MB |
| `work/.../mlx_v3_20261124/results/cache/` | 146 MB |
| `work/mlx_v3_research_extension/results/` | 6 MB |

Path A (offline scoring) needs the **raw/canonical JSONL** trees and `confirmation200/freeze.json`. Full B0 token summaries also need `results/cache/parent_verify/` under the v3 study.

## Step 1 — Python environment

Always use a virtual environment. On macOS, installing into the system Python often fails (PEP 668).

```bash
git clone https://github.com/wongngaisum/wice-evidence-claim-verification.git
cd wice-evidence-claim-verification
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-scores.txt
```

Optional check (no extra downloads):

```bash
python -m compileall -q outputs work
python reproduce.py                # usage: scores
```

- **Python:** 3.12+ recommended.
- **MLX v2 inference:** Apple Silicon + Metal; scoring scripts run on Linux/macOS with `requirements-scores.txt` only.

## Step 2 — Choose a path

| Goal | Path | Time / cost |
|------|------|-------------|
| Match **paper tables** from saved runs | **A — Offline scoring** | Minutes; no GPU/API |
| Rebuild data, retrieval, or run models from scratch | **B — Data & models**, then **C — Inference** | Hours–days; disk, GPU, or API |

### Path A — Offline scoring (recommended first)

After cloning GitHub (results already present):

```bash
python reproduce.py scores
```

Pipeline:

1. `mlx_v2_20261109/scripts/05_analyze.py --final`
2. `mlx_v3_20261124/scripts/12_summarize_all_conditions.py`
3. `17_evaluate_confirmation.py`
4. `19_evaluate_thinking_off.py`
5. `21_evaluate_closed_book.py` (needs B0-related `parent_verify` caches for full cost stats)
6. `22_summarize_parent_token_usage.py`

### Path B — Public WiCE data and BGE

```bash
pip install huggingface_hub
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/13_public_data.py
```

Requires pin files: `data/raw/repository_revision.txt`, `models/bge_revision.txt`, and study `data/split_manifest.json`. Then run v2 `01_prepare.py`, `02_evidence.py`, and v3 `01_prepare_v3.py` as in the main README.

Downloading WiCE JSONL alone does **not** reproduce paper metrics; it is a prerequisite for re-running inference (Path C), which may differ slightly from the frozen runs.

### Path C — Inference

- **v2:** `configs/requirements.lock.txt`, `00_models.py`, `03_smoke.py`, `06_execute.py`
- **v3:** `OPEN_ROUTER_API_KEY` in root `.env`; `work/.../docs/RUNBOOK.md`

Do not rename `mlx_v2_20261109` or `mlx_v3_20261124`.

## Frozen results layout (Path A)

| Location | Contents |
|----------|-----------|
| `outputs/.../mlx_v2_20261109/results/raw/*.jsonl` | Local MLX runs (e.g. `D1_A1_qwen_dev.jsonl`) |
| `work/.../mlx_v3_20261124/results/raw/*_canonical.jsonl` | API Dev (349 parents) per condition |
| `work/.../results/confirmation200/*_canonical.jsonl` | Frozen 200-parent confirmation |
| `work/.../results/confirmation200/freeze.json` | Confirmation parent ID list |
| `work/.../results/cache/parent_verify/` (optional) | Per-parent API token usage and closed-book **B0** |