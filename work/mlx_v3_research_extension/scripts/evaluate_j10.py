"""Evaluate J10 and both frozen J9 arms on one three-way intersection."""
from collections import Counter
import json
import re

from evaluate_j9 import OUT, PAPER, RAW, STUDY, read, tex
import run_offline_extension as m


def main():
    h4 = read("H4")
    ids = sorted(i for i,r in h4.items() if r.get("aggregation_skipped_reason")=="decomposition_not_aggregate_safe")
    j10 = m.index(m.read_jsonl(RAW/"J10_openrouter_h4reject126_canonical.jsonl"))
    arms = {"J9-A":read("J8_L1"),"J9-B":read("L1"),"J10":j10}
    assert set(ids)==set(j10) and len(ids)==126
    pairs = []
    for i in ids:
        gold=h4[i]["gold_label_eval_only"]
        assert all(r[i]["gold_label_eval_only"]==gold for r in arms.values())
        predictions={arm:m.prediction(rows[i]) for arm,rows in arms.items()}
        pairs.append(dict(parent_id=i,gold=gold,**predictions,common=all(predictions.values()),
                          j10_error=j10[i].get("validation_error") or (j10[i].get("validation") or {}).get("errors") or "",
                          j9_a_error=arms["J9-A"][i].get("validation_error") or ""))
    common=[r["parent_id"] for r in pairs if r["common"]]
    scores={}
    for arm,rows in arms.items():
        metric=m.metrics(rows.values(),common)
        scores[arm]=dict(valid=sum(bool(m.prediction(rows[i])) for i in ids),common=len(common),
                         correct=sum(m.prediction(rows[i])==h4[i]["gold_label_eval_only"] for i in common),
                         accuracy=metric["accuracy"],macro_f1=metric["macro_f1"],per_class=metric["per_class"])
    comparisons={}
    for arm in ("J9-A","J9-B"):
        rows=m.paired_rows([arms[arm][i] for i in common],[j10[i] for i in common],arm,"J10")
        comparisons[arm]={**m.mcnemar(rows),**m.bootstrap_delta(arms[arm].values(),j10.values(),common)}
    tags=Counter(u["logical_relation"] for r in j10.values() for u in r.get("units",[]))
    parents=m.index(m.read_jsonl(STUDY/"data/parents_dev.jsonl"))
    original_children=m.index(m.read_jsonl(RAW/"J_ungated_h4_children.jsonl"))
    relation_cues={
        "causal": r"\b(because|caused?|causes|causing|due to|led to|resulted in|as a result of|owing to)\b",
        "temporal": r"\b(before|after|since|until|during|when|while|then|later|earlier)\b",
        "conditional": r"\b(if|unless|provided that|on condition that)\b"}
    audit=[]
    for pid in ids:
        for relation,pattern in relation_cues.items():
            if not re.search(pattern,parents[pid]["claim"],re.I):
                continue
            def retained(texts):
                return any(re.search(pattern,text,re.I) for text in texts)
            audit.append(dict(parent_id=pid,relation=relation,
                parent_claim=parents[pid]["claim"],
                j9_has_cue=retained(c["text"] for c in original_children[pid]["children"]),
                j10_has_cue=retained(u["text"] for u in j10[pid].get("units",[]))))
    m.write_csv(OUT/"j10_relation_cue_audit.csv",audit)
    result=dict(cohort=len(ids),scores=scores,j10_minus_baseline=comparisons,unit_tags=tags,
                reused_old_children=sum(bool(c.get("reused_j9_child")) for r in j10.values() for c in r["children"]),
                reused_old_judges=sum(r.get("reused_from")=="J8_L1" for r in j10.values()))
    cache=RAW.parent/"cache"
    calls={"decomposition":[],"child":[],"parent":[]}
    for path in (cache/"j10_decomposition").glob("*.json"):
        entry=json.loads(path.read_text())
        if entry["parent_id"] in j10:
            for response in [*entry.get("previous_attempts",[]),entry["response"]]:
                calls["decomposition"].extend(x["response"] for x in response.get("hierarchical_call_log",[]))
    keys={c["cache_key_hash"] for r in j10.values() for c in r["children"]
          if not c.get("reused_j9_child") and c.get("cache_key_hash")}
    for key in keys:
        entry=json.loads((cache/"hierarchical_children"/(key+".json")).read_text())
        calls["child"].extend(x["raw_response"] for x in entry["attempts"])
    for r in j10.values():
        if r.get("cache_key_hash"):
            entry=json.loads((cache/"parent_verify"/(r["cache_key_hash"]+".json")).read_text())
            calls["parent"].extend(x["response"] for x in entry.get("parent_call_log",[]))
    result["archived_usage"]={stage:dict(calls=len(responses),
        prompt_tokens=sum((r.get("usage") or {}).get("prompt_tokens",0) or 0 for r in responses),
        completion_tokens=sum((r.get("usage") or {}).get("completion_tokens",0) or 0 for r in responses),
        reported_usd=sum((r.get("usage") or {}).get("cost",0) or 0 for r in responses))
        for stage,responses in calls.items()}
    m.write_csv(OUT/"j10_skipped_parent_pairs.csv",pairs)
    m.write_json(OUT/"j10_skipped_summary.json",result)
    lines=[r"\section{J10: Preserving relations during decomposition}",
           "J10 revisits the 126 H4 gate rejections. Given the parent alone, the decomposer must keep causes and effects, temporal anchors and ordered events, and conditions and consequences explicit within the text of a unit. It can return one intact unit. Each child uses the same shared top-five evidence policy as J9-A. The parent judge uses the same J8 instruction and ordered L1 source window. Its inputs omit the relation tags, so the wording of the units carries the relation. J9-A and J9-B use their frozen predictions.",
           r"\begin{center}\begin{tabular}{lrrr}\toprule Strategy & Valid / 126 & Accuracy & Macro-F1 \\ \midrule"]
    for arm,sc in scores.items():
        lines.append(f"{arm} & {sc['valid']} & {sc['accuracy']:.3f} & {sc['macro_f1']:.3f} "+r"\\")
    lines.extend([r"\bottomrule\end{tabular}\end{center}",f"All scores use the same {len(common)} parents."])
    for arm,c in comparisons.items():
        lines.append(f"Against {arm}, J10 alone was correct on {c['c_new_only_correct']} and the baseline alone on "
                     f"{c['b_baseline_only_correct']}. The J10 macro-F1 difference was {c['delta_macro_f1']:+.3f} "
                     f"(paired 95\\% bootstrap interval [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}], "
                     f"exact McNemar $p={c['mcnemar_exact_p']:.3f}$ for accuracy).")
    lines.append("The model assigned the following unit tags: "+", ".join(f"{tex(t)} ({n})" for t,n in sorted(tags.items()))+
                 ". These counts describe generated units. They do not measure semantic faithfulness.")
    for relation in relation_cues:
        subset=[r for r in audit if r["relation"]==relation]
        if subset:
            lines.append(f"Of {len(subset)} parents with an explicit {relation} cue in the lexical audit, "
                         f"at least one cue of the same family appears in units for "
                         f"{sum(r['j9_has_cue'] for r in subset)} under J9-A and "
                         f"{sum(r['j10_has_cue'] for r in subset)} under J10.")
    lines.append("The cue audit allows synonyms from the same short list and does not verify argument direction, scope, or semantic equivalence.")
    seen=set()
    for tag in ("CAUSAL","TEMPORAL","CONDITIONAL"):
        for i in common:
            u=next((u for u in j10[i].get("units",[]) if u["logical_relation"]==tag and
                    (tag!="CONDITIONAL" or re.search(r"\b(if|unless)\b",u["text"],re.I))),None)
            if not u or i in seen:
                continue
            seen.add(i)
            lines.extend([r"\paragraph{"+tex(f"{tag}: {i}")+"} "+tex(parents[i]["claim"]),
                          "Generated unit: "+tex(u["text"]),
                          "Gold: "+tex(parents[i]["gold_label"])+". "+
                          "; ".join(arm+": "+tex(m.prediction(rows[i])) for arm,rows in arms.items())+"."])
            break
    lines.extend([r"\paragraph{Decomposition instruction.}", tex((STUDY/"prompts/J10_decomposition.txt").read_text().strip()),
                  "The instruction was followed by the original claim alone. Source-span and citation checks were applied before scoring. "
                  "One cache-first retry was allowed for unresolved claims. The paired bootstrap used 10,000 parent resamples (seed 42)."])
    (PAPER/"j10_appendix.tex").write_text("\n\n".join(lines)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
