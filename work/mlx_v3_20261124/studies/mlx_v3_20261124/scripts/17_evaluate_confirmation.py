"""Paired evaluation of the frozen confirmation comparisons."""
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S.parents[2]/"mlx_v3_research_extension/scripts"))
import run_offline_extension as metrics
from evaluate_j_extensions import paired

out = S/"results/confirmation200"
ids = json.loads((out/"freeze.json").read_text())["ids"]
systems = {}
summary = {"coverage": {}, "contrasts": []}
for name in ("L1","L2","J8_L1"):
    rows = metrics.read_jsonl(out/(name+"_canonical.jsonl"))
    assert len(rows)==len(ids) and sorted(r["parent_id"] for r in rows)==ids
    systems[name]={r["parent_id"]:r for r in rows if metrics.prediction(r) in metrics.LABELS}
    summary["coverage"][name]=len(systems[name])

for base,new in (("L2","L1"),("L1","J8_L1")):
    common=sorted(systems[base].keys() & systems[new].keys())
    result=dict(baseline=base,comparison=new,common_ids=common)
    for name in (base,new):
        rows=[systems[name][i] for i in common]
        scores=metrics.metrics(rows,common)
        result[name]={k:scores[k] for k in ("accuracy","macro_f1")}
    result.update(paired(systems[base],systems[new],common))
    summary["contrasts"].append(result)
(out/"paired_results.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,default=str,indent=2))
