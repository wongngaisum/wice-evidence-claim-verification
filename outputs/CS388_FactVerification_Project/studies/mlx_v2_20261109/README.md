# Local MLX study (`mlx_v2_20261109`)

Five instruction-tuned model families on 349 WiCE Dev parents, with a reserved 200-parent confirmation cohort. Source-relative labels are not remapped to FEVER.

## Environment

Apple Silicon + Metal. From the **repository root**, use Python 3.12 and install `configs/requirements.lock.txt`. Download data and embeddings:

```bash
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/13_public_data.py
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/00_models.py
```

## Run inference (optional)

```bash
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/01_prepare.py
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/02_evidence.py
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/03_smoke.py
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/06_execute.py
```

Preserved `results/raw/` and `results/cache/` are reused on reruns unless moved aside. See `configs/protocol.json` and root `README.md`.

## Offline metrics

From the repository root (uses saved `results/raw/`):

```bash
python outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109/scripts/05_analyze.py --final
```

Or run the full local + API scoring pipeline:

```bash
python reproduce.py scores
```

Auxiliary retrieval diagnostics: `scripts/16_decomposition_retrieval_metrics.py --split dev` (or `confirmation`).