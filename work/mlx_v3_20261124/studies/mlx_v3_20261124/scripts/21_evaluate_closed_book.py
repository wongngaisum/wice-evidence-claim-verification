"""Paired score and cost audit for the API zero-evidence baseline."""
import csv
import json
import sys
from pathlib import Path

S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S.parents[2]/"mlx_v3_research_extension/scripts"))
import run_offline_extension as m
from evaluate_j_extensions import paired

rows_out=[]
report={}
for scope,base in (
    ("dev349",S/"results/raw"),
    ("confirmation200",S/"results/confirmation200"),
):
    path=(base/"B0_openrouter_dev349_canonical.jsonl" if scope=="dev349"
          else base/"B0_canonical.jsonl")
    zero={r["parent_id"]:r for r in m.read_jsonl(path)}
    ids=sorted(zero)
    assert len(ids)==(349 if scope=="dev349" else 200)
    valid={pid:r for pid,r in zero.items() if m.prediction(r)}
    info={"n":len(ids),"coverage":len(valid),"metrics":m.metrics(list(zero.values()),ids),
          "comparisons":{},"usage":{"calls":0,"prompt_tokens":0,"completion_tokens":0,"reasoning_tokens":0,"cost_usd":0.0}}
    for r in zero.values():
        cache=json.loads((S/"results/cache/parent_verify"/(r["cache_key_hash"]+".json")).read_text())
        assert cache["evidence_ids_presented"]==[]
        calls=[a["response"] for a in cache.get("parent_call_log",[])]
        for call in calls:
            usage=call.get("usage") or {}
            info["usage"]["calls"]+=1
            for key in ("prompt_tokens","completion_tokens"):
                info["usage"][key]+=usage.get(key) or 0
            info["usage"]["reasoning_tokens"]+=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            info["usage"]["cost_usd"]+=usage.get("cost") or 0
    for name in ("L1","L2"):
        comparison=(base/(f"{name}_openrouter_dev349_canonical.jsonl" if scope=="dev349"
                          else f"{name}_canonical.jsonl"))
        other={r["parent_id"]:r for r in m.read_jsonl(comparison) if m.prediction(r)}
        common=sorted(valid.keys()&other.keys())
        result={"common_n":len(common),"baseline":{k:m.metrics(list(valid.values()),common)[k] for k in ("accuracy","macro_f1")},
                "with_evidence":{k:m.metrics(list(other.values()),common)[k] for k in ("accuracy","macro_f1")}}
        result.update(paired(valid,other,common))
        info["comparisons"][name]=result
        rows_out.append({"scope":scope,"comparison":name,"baseline_coverage":len(valid),
                         "evidence_coverage":len(other),"matched_n":len(common),
                         "baseline_accuracy":result["baseline"]["accuracy"],
                         "baseline_macro_f1":result["baseline"]["macro_f1"],
                         "evidence_accuracy":result["with_evidence"]["accuracy"],
                         "evidence_macro_f1":result["with_evidence"]["macro_f1"],
                         "delta_macro_f1":result["delta_macro_f1"],
                         "ci95_low":result["ci95_low"],"ci95_high":result["ci95_high"],
                         "baseline_only_correct":result["b_baseline_only_correct"],
                         "evidence_only_correct":result["c_new_only_correct"],
                         "mcnemar_exact_p":result["mcnemar_exact_p"]})
    report[scope]=info
out=S/"results/metrics"
(out/"closed_book_api.json").write_text(json.dumps(report,indent=2)+"\n")
with (out/"closed_book_api_paired.csv").open("w",newline="") as f:
 writer=csv.DictWriter(f,fieldnames=rows_out[0]);writer.writeheader();writer.writerows(rows_out)
print(json.dumps({"coverage":{scope:r["coverage"] for scope,r in report.items()},"pairs":rows_out},indent=2))
