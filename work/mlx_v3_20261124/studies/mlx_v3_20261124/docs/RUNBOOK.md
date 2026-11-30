# MLX v3 experiment RUNBOOK

Working directory: `work/mlx_v3_20261124`  
Python: `outputs/CS388_FactVerification_Project/.venv/bin/python` (or `$PY`)  
API: `OPEN_ROUTER_API_KEY` in repo `.env`

## Prepare (once)

```bash
cd work/mlx_v3_20261124
export PY=../outputs/CS388_FactVerification_Project/.venv/bin/python
$PY studies/mlx_v3_20261124/scripts/00_audit_data_fields.py
$PY studies/mlx_v3_20261124/scripts/01_prepare_v3.py
$PY studies/mlx_v3_20261124/scripts/11_estimate_api_calls.py
```

Model used below: `deepseek/deepseek-v4.1-flash` (replace if needed).

## Pilot (n=25, pipeline check)

```bash
# Parent baselines P1–P4
for C in P1 P2 P3 P4; do
  $PY studies/mlx_v3_20261124/scripts/03_run_parent.py --condition $C --model deepseek/deepseek-v4.1-flash
done

# Hierarchical H1–H5
for C in H1 H2 H3 H4 H5; do
  $PY studies/mlx_v3_20261124/scripts/04_run_hierarchical.py --condition $C --model deepseek/deepseek-v4.1-flash
done

$PY studies/mlx_v3_20261124/scripts/05_run_d2_h.py --model deepseek/deepseek-v4.1-flash

for C in C1 C2; do
  $PY studies/mlx_v3_20261124/scripts/07_run_ctx_decomposition.py --condition $C --model deepseek/deepseek-v4.1-flash
done

for C in L1 L2 L3 L4 L5; do
  $PY studies/mlx_v3_20261124/scripts/08_run_evidence_length.py --condition $C --model deepseek/deepseek-v4.1-flash
done

$PY studies/mlx_v3_20261124/scripts/05_compare_h1_h2.py
$PY studies/mlx_v3_20261124/scripts/10_update_experiment_status.py
```

## Full Dev (349 parents)

Append `--full-dev` to every runner above, e.g.:

```bash
$PY studies/mlx_v3_20261124/scripts/04_run_hierarchical.py \
  --condition H1 --model deepseek/deepseek-v4.1-flash --full-dev

$PY studies/mlx_v3_20261124/scripts/04_run_hierarchical.py \
  --condition H2 --model deepseek/deepseek-v4.1-flash --full-dev

$PY studies/mlx_v3_20261124/scripts/05_compare_h1_h2.py --tag dev349
```

**Recommended order for H1/H2 full Dev:** H1 first (no retriever load), then H2. Re-runs skip successful child cache entries.

## Metrics (any completed canonical file)

```bash
$PY studies/mlx_v3_20261124/scripts/09_eval_canonical.py \
  --canonical studies/mlx_v3_20261124/results/raw/H1_openrouter_dev349_canonical.jsonl
```

## Outputs

| Pattern | Meaning |
|---------|---------|
| `results/raw/{COND}_openrouter_{pilot_v25\|dev349}_canonical.jsonl` | One row per parent |
| `results/cache/hierarchical_children/` | H* / D2H child cache |
| `results/cache/parent_verify/` | P* / L* parent cache |
| `results/cache/decomposition/` | C* / H4 / H5 / D2H decomposition |
| `results/metrics/` | Comparisons, eval JSON, estimates |

## Tests (no API)

```bash
$PY studies/mlx_v3_20261124/scripts/test_wice_aggregate.py
$PY studies/mlx_v3_20261124/scripts/test_hierarchical_recovery.py
```

## Caveats

- **H3 / L5** use gold `supporting_sentences` for diagnostic oracle retrieval only (eval held out of prompts).
- **H4/H5/D2-H** skip parents when `can_aggregate_safely` fails on decomposition.
- **L1** may truncate very long pools (`max_pool=120` sentences in code).
- Do not report conditions as complete until `10_update_experiment_status.py` shows `complete` for `dev349`.