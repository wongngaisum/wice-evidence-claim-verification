# MLX / OpenRouter v3 — Hierarchical WiCE Verification

Extension of **From Claims to Verdicts** (v2). The completed five-family MLX study, 349-parent Dev, confirmation holdout, and D1/D2 retrieval are **preserved** under `docs/v2_lineage.txt` and are never overwritten here.

## Layout

| Path | Role |
|------|------|
| `work/mlx_v3_20261124/` | Project root (`ROOT` for `src.common`) |
| `studies/mlx_v3_20261124/` | This study |
| `data/raw` | Symlink → frozen WiCE JSONL |
| `results/raw/retrieval_claim_dev.jsonl` | Pinned v2 D1 rankings |

## Quick start

From repository root (loads `OPEN_ROUTER_API_KEY` from `.env`):

```bash
python studies/mlx_v3_20261124/scripts/00_audit_data_fields.py
python studies/mlx_v3_20261124/scripts/01_prepare_v3.py
python studies/mlx_v3_20261124/scripts/test_wice_aggregate.py
python studies/mlx_v3_20261124/scripts/02_pilot_structured_output.py --n 3
```

Paths above assume `cd work/mlx_v3_20261124` first.

All experiment runners and full command list: **`docs/RUNBOOK.md`**.

## Experiment registry

See `configs/protocol.json` for P / H / D2-R vs D2-H / Ctx / L conditions. Run `scripts/10_update_experiment_status.py` after batches; only report conditions with `status: complete` in `docs/experiment_status.json`.

## Acknowledgement

During the preparation of this work, the author used AI-assisted tools for code drafting. All generated code was critically evaluated and manually verified for correctness.