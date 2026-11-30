#!/usr/bin/env python3
"""Generate remaining low-cost Phase 2/3/4 diagnostic tables from saved runs."""
import csv, json
from collections import Counter
from pathlib import Path

LABELS = ["supported", "partially_supported", "not_supported"]
ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT.parents[0] / "mlx_v3_20261124" / "studies" / "mlx_v3_20261124"
RAW = V3 / "results" / "raw"
OUT = ROOT / "results" / "analysis"

def jl(p): return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
def ix(rows): return {r["parent_id"]: r for r in rows}
def pred(r): return r.get("parent_prediction", r.get("prediction")) if r.get("parent_prediction", r.get("prediction")) in LABELS else None
def write_csv(p, rows):
    rows=list(rows); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]) if rows else []); w.writeheader(); w.writerows(rows)

def main():
    runs={n:jl(RAW/f"{n}_openrouter_dev349_canonical.jsonl") for n in ["L1","L2","L3","L4","L5","P1","P2","P3","P4","H1","H2","H3"]}
    maps={n:ix(r) for n,r in runs.items()}; gold={r["parent_id"]:r.get("gold_label_eval_only",r.get("gold_label")) for r in runs["L1"]}
    children=json.loads((V3/"data/gold_children_dev.json").read_text(encoding="utf-8"))
    coverage=[]
    for cond in ["L1","L2","L3","L4","L5"]:
        for pid,r in maps[cond].items():
            shown=set(r.get("evidence_ids_presented",[])); child_sets=[set(s) for c in children.get(pid,[]) for s in c.get("supporting_sentences",[]) if s]
            gold_union=set().union(*child_sets) if child_sets else set(); covered=len(gold_union & shown); complete=bool(gold_union) and gold_union <= shown
            coverage.append({"condition":cond,"parent_id":pid,"gold_label":gold[pid],"evidence_count":len(shown),"gold_evidence_count":len(gold_union),"gold_evidence_recall":covered/len(gold_union) if gold_union else None,"complete_gold_coverage":complete,"has_gold_positive":bool(gold_union)})
    write_csv(OUT/"evidence_coverage_analysis.csv",coverage)
    dis=[]
    for pid in sorted(set(maps["L1"])&set(maps["L5"])):
        a,b=maps["L1"][pid],maps["L5"][pid]; pa,pb=pred(a),pred(b); g=gold[pid]
        if pa!=pb: dis.append({"parent_id":pid,"gold":g,"L1":pa,"L5":pb,"L1_correct":pa==g,"L5_correct":pb==g,"L1_evidence_count":len(a.get("evidence_ids_presented",[])),"L5_evidence_count":len(b.get("evidence_ids_presented",[])),"L1_evidence_access":json.dumps(a.get("evidence_access_meta",{}),sort_keys=True),"L5_evidence_access":json.dumps(b.get("evidence_access_meta",{}),sort_keys=True)})
    write_csv(OUT/"l1_l5_disagreements.csv",dis)
    write_csv(OUT/"l1_l5_context_examples.csv",dis[:30])
    # Error diversity for all complete direct systems.
    names=["P1","P2","P3","P4","L1","L2","L3","L4","L5","H1","H2","H3"]
    rows=[]
    for i,a in enumerate(names):
        for b in names[i+1:]:
            ids=sorted(set(maps[a])&set(maps[b])); both=one=double=disagree=oracle=0
            for pid in ids:
                ca=pred(maps[a][pid])==gold[pid]; cb=pred(maps[b][pid])==gold[pid]; both+=ca and cb; one+=(ca != cb); double+=not ca and not cb; disagree+=pred(maps[a][pid])!=pred(maps[b][pid]); oracle+=ca or cb
            rows.append({"a":a,"b":b,"n":len(ids),"agreement":1-disagree/len(ids),"disagreement":disagree/len(ids),"both_correct":both/len(ids),"one_correct":one/len(ids),"double_fault":double/len(ids),"oracle_accuracy":oracle/len(ids)})
    write_csv(ROOT/"results/ensembles/ensemble_error_diversity.csv",rows)
    # Representative automatically selected examples: all L1/L2 transitions plus L1/L5 disagreements, capped for review.
    examples=[]
    for pid in sorted(set(maps["L1"])&set(maps["L2"])):
        a,b=pred(maps["L1"][pid]),pred(maps["L2"][pid]); g=gold[pid]
        if a!=b:
            examples.append({"parent_id":pid,"category":"L1_vs_L2_prediction_disagreement","gold":g,"predictions":{"L1":a,"L2":b},"manual_verified":False})
    (OUT/"error_examples.jsonl").write_text("".join(json.dumps(x)+"\n" for x in examples[:100]),encoding="utf-8")
    json.dump({"n_disagreements":len(dis),"l1_correct_l5_wrong":sum(x["L1_correct"] and not x["L5_correct"] for x in dis),"l5_correct_l1_wrong":sum(x["L5_correct"] and not x["L1_correct"] for x in dis),"interpretation":"Descriptive only; attribution requires case inspection."},(OUT/"l1_l5_significance.json").open("w"),indent=2)

if __name__=="__main__": main()
