# WiCE v3 Research Extension

This is a separate, cache-first extension study. It does not overwrite the frozen v2/v3 study.

## Offline Stage A

```bash
PY=outputs/CS388_FactVerification_Project/.venv/bin/python
$PY work/mlx_v3_research_extension/scripts/run_offline_extension.py --bootstrap 10000
$PY work/mlx_v3_research_extension/scripts/audit_llm_aggregation.py
$PY -m unittest discover -s work/mlx_v3_research_extension/tests -v
```

Outputs are under `results/analysis/`, `results/metrics/`, and `results/ensembles/`.

## J-series status

`configs/llm_aggregation_protocol.json`, the parent-judge prompt, cache audit, and execution-status artifacts are implemented. J1–J8 predictions are intentionally not executed: the current run has no explicit additional API budget. Existing child caches are audited without fabricating missing subclaim/evidence text.

## Reproducibility policy

All joins use `parent_id`; invalid/missing predictions remain distinct from semantic labels; H4/H5/D2H are completed selective experiments and are reported with their observed coverage plus a documented full-denominator policy; gold-decomposition and oracle-evidence conditions remain diagnostic only.
