#!/usr/bin/env python3
"""Estimate OpenRouter calls for full Dev (349 parents)."""

import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S.parents[1]))
from src.common import write_json

gold = json.loads((S / "data/gold_children_dev.json").read_text())
n_parents = len(gold)
n_children = sum(len(v) for v in gold.values())
avg_children = round(n_children / n_parents, 2)

estimates = {
    "n_parents": n_parents,
    "n_gold_children": n_children,
    "avg_children_per_parent": avg_children,
    "api_calls_if_all_fresh": {
        "P1-P4_each": n_parents,
        "H1_H2_H3_each": n_children,
        "H4_H5_D2H_each_decomp_plus_child": n_parents + n_children,
        "L1-L5_each": n_parents,
        "C1_C2_decomposition_only": n_parents,
    },
    "notes": [
        "Cached children are skipped on re-run; counts are upper bounds.",
        "H4/H5/D2-H add one decomposition call per parent when cache cold.",
        "Pilot v25 uses 25 parents only.",
    ],
}
out = S / "results/metrics/dev349_api_call_estimates.json"
write_json(out, estimates)
print(json.dumps(estimates, indent=2))
print("Wrote", out)


if __name__ == "__main__":
    pass