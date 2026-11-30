"""Score zero-verified thinking-off arms on common confirmation parent IDs."""
import json
import sys
from pathlib import Path

study=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(study.parents[2]/"mlx_v3_research_extension/scripts"))
import run_offline_extension as metrics
from evaluate_j_extensions import paired

out=study/"results/confirmation200"
ids=json.loads((out/"freeze.json").read_text())["ids"]
systems={}
summary={"arms":{},"comparisons":[]}
for name in ("L1","L2","L1_off","L2_off"):
    rows=metrics.read_jsonl(out/(name+"_canonical.jsonl"))
    assert sorted(r["parent_id"] for r in rows)==ids
    systems[name]={r["parent_id"]:r for r in rows if r["parent_prediction"] in metrics.LABELS and r.get("zero_verified",True)}
    arm={"valid":len(systems[name]),"attempted":len(rows)}
    if name.endswith("_off"):
        counts=[t for r in rows for t in r["attempt_reasoning_tokens"]]
        arm.update(zero=sum(t==0 for t in counts),missing=counts.count(None),
            nonzero=sum(t is not None and t>0 for t in counts),attempts=len(counts),
            unverified=[r["parent_id"] for r in rows if not r["zero_verified"]])
    summary["arms"][name]=arm

for left,right in (("L1","L1_off"),("L2","L2_off"),("L2_off","L1_off")):
    common=sorted(systems[left].keys() & systems[right].keys())
    row=dict(baseline=left,comparison=right,common_ids=common)
    for k in (left,right):
        values=metrics.metrics(list(systems[k].values()),common)
        row[k]={key:values[key] for key in ("accuracy","macro_f1")}
    row.update(paired(systems[left],systems[right],common))
    summary["comparisons"].append(row)
(out/"thinking_off_paired.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary["arms"])
for row in summary["comparisons"]:
    print({k:v for k,v in row.items() if k!="common_ids"})
