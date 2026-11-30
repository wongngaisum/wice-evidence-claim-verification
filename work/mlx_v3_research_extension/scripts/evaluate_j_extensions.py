#!/usr/bin/env python3
"""Score evidence policies and matched child-, model-judge- and prompt-votes."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import run_offline_extension as m

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent/"mlx_v3_20261124/studies/mlx_v3_20261124/results/raw"
OUT = ROOT/"results"

def records(name):
    path = RAW / f"{name}_openrouter_dev349_canonical.jsonl"
    return {r["parent_id"]:r for r in m.read_jsonl(path) if m.prediction(r)} if path.exists() else {}

def paired(baseline, new, ids):
    left, right = [[mapping[pid] for pid in ids] for mapping in (baseline,new)]
    return {**m.mcnemar(m.paired_rows(left,right,"baseline","new")),
            **m.bootstrap_delta(left,right,ids)}

def usage_summary():
    groups = defaultdict(lambda: dict(archived_calls=0, calls_with_usage=0,
        prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, reported_usd=0.0, request_seconds=0.0))
    seen = set()
    for directory in ("parent_verify", "hierarchical_children"):
        for path in (RAW.parent/"cache"/directory).glob("*.json"):
            entry = json.loads(path.read_text())
            key = entry.get("cache_key") or {}
            if not key.get("experiment_id","").startswith("J"):
                continue
            if directory == "parent_verify":
                calls = [a["response"] for a in entry.get("parent_call_log",[]) if a.get("response")]
                if not calls and entry.get("raw_response"):
                    calls = [entry["raw_response"]]
            else:
                calls = [a["raw_response"] for a in entry.get("attempts",[]) if a.get("raw_response")]
            group = groups[(key["experiment_id"],key["model"])]
            for call in calls:
                endpoint = call.get("endpoint_id")
                if endpoint and endpoint in seen:
                    continue
                if endpoint:
                    seen.add(endpoint)
                usage = call.get("usage") or {}
                group["archived_calls"] += 1
                group["calls_with_usage"] += bool(usage)
                group["reported_usd"] += usage.get("cost") or 0
                group["request_seconds"] += call.get("latency_s") or 0
                for field in ("prompt_tokens","completion_tokens"):
                    group[field] += usage.get(field) or 0
                group["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return [dict(experiment_id=name,model=model,**data) for (name,model),data in sorted(groups.items())]

def main():
    reference = records("J5")
    indiv, votes = [], []
    for name in ("J3","J6","J8"):
        base = records(name)
        for policy in ("union_child_inputs","union_child_inputs_flat","union_child_citations","parent_top5","L3","L1"):
            variant = name if policy == "union_child_inputs" else name+"_"+policy
            rows = records(variant)
            if not rows:
                continue
            ids = sorted(rows.keys() & base.keys())
            scores = m.metrics(rows.values(), ids)
            expected = 223 if name == "J6" else 349
            saved = len(m.read_jsonl(RAW/f"{variant}_openrouter_dev349_canonical.jsonl"))
            row = dict(condition=variant, baseline=name, policy=policy, n=len(ids),
                       expected=expected, saved=saved, valid=len(rows), coverage=len(rows)/expected,
                       accuracy=scores["accuracy"], macro_f1=scores["macro_f1"])
            if variant != name:
                row.update(paired(base,rows,ids))
            indiv.append(row)
    for kind, extras in (("multi_model",["J5_judge_qwen","J5_judge_mistral"]),
                         ("multi_prompt",["J5_prompt_coverage","J5_prompt_scope"])):
        members = {c:records(c) for c in ["J5",*extras]}
        ids = sorted(set.intersection(*(set(mp) for mp in members.values())))
        if not ids:
            continue
        for name,rows in members.items():
            scores = m.metrics(rows.values(), ids)
            indiv.append(dict(condition=name,baseline="J5",policy=kind,n=len(ids),
                              expected=223,valid=len(rows),coverage=len(rows)/223,
                              accuracy=scores["accuracy"],macro_f1=scores["macro_f1"]))
        best = max(members,key=lambda n:m.metrics(members[n].values(),ids)["macro_f1"])
        folds = {pid:int(hashlib.sha256(pid.encode()).hexdigest(),16)%5 for pid in ids}
        for voting in ("equal","five_fold_macro_f1"):
            predictions = []
            for fold in range(5):
                held = [pid for pid in ids if folds[pid]==fold]
                train = [pid for pid in ids if folds[pid]!=fold]
                weights = ({n:m.metrics(mp.values(),train)["macro_f1"] for n,mp in members.items()}
                           if voting != "equal" else None)
                predictions.extend(m.plurality(members,held,weights))
            scores = m.metrics(predictions)
            votes.append(dict(level=kind,rule=voting,members="+".join(members),strongest=best,
                accuracy=scores["accuracy"],macro_f1=scores["macro_f1"],
                **paired(members[best],m.index(predictions),ids)))
    child = records("J5_child_vote_qwen_mistral")
    if child:
        singles = {n:records(n) for n in ["J5","J5_child_qwen","J5_child_mistral"]}
        ids = sorted(set(child).intersection(*(set(mp) for mp in singles.values())))
        if ids:
            scores = m.metrics(child.values(),ids)
            best = max(singles,key=lambda n:m.metrics(singles[n].values(),ids)["macro_f1"])
            for name,rows in singles.items():
                ss=m.metrics(rows.values(),ids)
                indiv.append(dict(condition=name,baseline="J5",policy="single_child_model",n=len(ids),
                                  expected=223,valid=len(rows),coverage=len(rows)/223,
                                  accuracy=ss["accuracy"],macro_f1=ss["macro_f1"]))
            votes.append(dict(level="child_multi_model",rule="equal",members="deepseek+qwen+mistral",
                strongest=best,accuracy=scores["accuracy"],macro_f1=scores["macro_f1"],
                **paired(singles[best],child,ids)))
    direct = records("L1")
    comparisons = []
    for name in ("J3_L1","J6_L1","J8_L1"):
        rows = records(name)
        ids = sorted(rows.keys() & direct.keys())
        if ids:
            comparisons.append(dict(condition=name, baseline="L1", common_n=len(ids),
                direct_macro_f1=m.metrics(direct.values(),ids)["macro_f1"],
                judge_macro_f1=m.metrics(rows.values(),ids)["macro_f1"], **paired(direct,rows,ids)))
    local = m.index(json.loads((OUT/"ensembles/E1_v2_plurality.json").read_text()))
    members = {"L1":direct, "J8_L1":records("J8_L1"), "v2_plurality":local}
    ids=sorted(set.intersection(*(set(v) for v in members.values())))
    ids=[pid for pid in ids if all(m.prediction(mp[pid]) for mp in members.values())]
    if ids:
        best = max(members,key=lambda n:m.metrics(members[n].values(),ids)["macro_f1"])
        voted=m.plurality(members,ids)
        scores=m.metrics(voted)
        votes.append(dict(level="cross_strategy",rule="equal",members="+".join(members),
            strongest=best,accuracy=scores["accuracy"],macro_f1=scores["macro_f1"],
            **paired(members[best],m.index(voted),ids)))
    usage = usage_summary()
    m.write_csv(OUT/"metrics/j_archived_usage.csv",usage)
    if comparisons:
        m.write_csv(OUT/"analysis/j_large_context_vs_direct.csv",comparisons)
    for path,rows in [(OUT/"metrics/j_extended_conditions_summary.csv",indiv),
                      (OUT/"ensembles/j_extended_voting.csv",votes)]:
        if rows:
            m.write_csv(path,rows,list(dict.fromkeys(k for r in rows for k in r)))

    all_votes_path = OUT/"ensembles/hierarchical_majority_voting.csv"
    if all_votes_path.exists():
        with all_votes_path.open() as f:
            combined = [r for r in csv.DictReader(f) if r.get("ensemble") and not r.get("rule")]
        for v in votes:
            combined.append(dict(ensemble=v["members"], level=v["level"], common_n=v["n"],
                accuracy=v["accuracy"], macro_f1=v["macro_f1"], strongest_constituent=v["strongest"],
                strongest_macro_f1=v["macro_f1"]-v["delta_macro_f1"], delta_macro_f1=v["delta_macro_f1"],
                rule=v["rule"], ci95_low=v["ci95_low"], ci95_high=v["ci95_high"], mcnemar_exact_p=v["mcnemar_exact_p"]))
        m.write_csv(all_votes_path,combined,list(dict.fromkeys(k for r in combined for k in r)))
    report = OUT/"analysis/llm_aggregation_extensions.md"
    lines = ["# Additional parent evidence and voting results", "",
        "Scores use the common parents with valid predictions. J3 uses gold subclaims. "
        "J6 is restricted to H4-accepted parents. J8 includes previously rejected decompositions.", "",
        "| Condition | Evidence or voting comparison | Paired parents | Own coverage | Accuracy | Macro-F1 |",
        "|---|---|---:|---:|---:|---:|"]
    for row in indiv:
        lines.append(f"| {row['condition']} | {row['policy']} | {row['n']} | {row['valid']}/{row['expected']} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} |")
    lines.extend(["", "## Voting", "", "| Level | Rule | Valid parents | Macro-F1 | Strongest member | Difference |",
                  "|---|---|---:|---:|---|---:|"])
    for row in votes:
        lines.append(f"| {row['level']} | {row['rule']} | {row['n']} | {row['macro_f1']:.3f} | "
                     f"{row['strongest']} | {row['delta_macro_f1']:+.3f} |")
    lines.extend(["", "GPT-4.1-mini and Gemini 2.5 Flash returned provider HTTP 403 on the first parent. "
                  "Their full runs were skipped. Equal plurality resolves ties in the order "
                  "not supported, partially supported, supported. Performance weights use macro-F1 "
                  "on the other four parent-ID folds. The strongest constituent is selected descriptively on Dev.",
                  "", "The base evidence condition groups sentences by child. The additional policies append one "
                  "evidence list after the child records. Differences relative to the base also include this presentation change. " 
                  "The flat input union deduplicates in first-presentation order. The cited union uses ascending sentence ID. " 
                  "Parent Top-5, L3 and L1 use their frozen presentation order.",
                  "", "Unadjusted paired statistical intervals and tests are in the companion CSVs."])
    lines.extend(["", "## Direct large-context comparisons", "",
        "| Judge | Common parents | L1 macro-F1 | Judge macro-F1 | Difference and paired 95% CI |",
        "|---|---:|---:|---:|---|"])
    for row in comparisons:
        lines.append(f"| {row['condition']} | {row['common_n']} | {row['direct_macro_f1']:.3f} | "
                     f"{row['judge_macro_f1']:.3f} | {row['delta_macro_f1']:+.3f} "
                     f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}] |")
    total = sum(r["reported_usd"] for r in usage)
    lines.extend(["", f"Archived OpenRouter usage across J parent and child caches totals USD {total:.4f}. "
        "This is a lower bound because some earlier raw responses and overwritten failed attempts are unavailable. "
        "The usage CSV gives observed token counts, reasoning tokens, and summed request latency by experiment and model."])
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
