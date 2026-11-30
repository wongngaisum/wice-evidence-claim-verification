#!/usr/bin/env python3
import csv
import importlib.util
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
V3 = BASE.parents[0] / "mlx_v3_20261124" / "studies" / "mlx_v3_20261124"
RAW = V3 / "results/raw"
OUT = BASE / "results"
spec = importlib.util.spec_from_file_location("offline", BASE / "scripts/run_offline_extension.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def load(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs = {n: load(RAW / f"{n}_openrouter_dev349_canonical.jsonl") for n in [f"J{i}" for i in range(1, 9)]}
    rows = []
    for name, records in runs.items():
        valid = [r for r in records if mod.prediction(r)]
        scores = mod.metrics(valid)
        total = 223 if name in ("J4", "J5", "J6") else 349
        calls = []
        for r in records:
            key = r.get("cache_key_hash")
            path = V3 / "results/cache/parent_verify" / f"{key}.json"
            if key and path.exists():
                cache = json.loads(path.read_text())
                attempts = cache.get("parent_call_log") or []
                calls.extend(a["response"] for a in attempts if a.get("response"))
                if not attempts and cache.get("raw_response"):
                    calls.append(cache["raw_response"])
            elif r.get("parent_judge_response"):
                calls.append(r["parent_judge_response"])
        usages = [c.get("usage") or {} for c in calls]
        rows.append(dict(condition=name, n=total, valid=len(valid), saved=len(records),
            coverage=len(valid)/total, dev349_coverage=len(valid)/349, invalid_or_missing=total-len(valid),
            accuracy=scores["accuracy"], macro_f1=scores["macro_f1"], archived_responses=len(calls),
            reported_prompt_tokens=sum(u.get("prompt_tokens",0) for u in usages),
            reported_completion_tokens=sum(u.get("completion_tokens",0) for u in usages),
            reported_reasoning_tokens=sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens",0) or 0 for u in usages),
            reported_usd=sum(u.get("cost") or 0 for u in usages),
            summed_request_seconds=sum(c.get("latency_s") or 0 for c in calls),
            reused_accepted=sum(bool(r.get("reused_from_condition")) for r in records),
            label_only=sum(bool(r.get("recovery_source")) for r in records)))
    write_csv(OUT / "metrics/j_conditions_summary.csv", rows)

    sources = dict(runs)
    for name in ["H1", "H4", "L1", "P2", "D2H"]:
        sources[name] = load(V3 / f"results/raw/{name}_openrouter_dev349_canonical.jsonl")
    comparisons = [("H1", "J1"), ("J1", "J2"), ("J2", "J3"), ("H4", "J5"), ("J4", "J5"), ("J5", "J6"), ("H4", "J6"), ("J5", "J7"), ("J7", "J8"), ("L1", "J8")]
    significance, transitions = [], []
    for a, b in comparisons:
        ia, ib = ({r["parent_id"]: r for r in sources[c] if mod.prediction(r)} for c in (a, b))
        ids = sorted(set(ia) & set(ib))
        paired = mod.paired_rows(ia.values(), ib.values(), a, b)
        significance.append({"comparison": f"{a}_vs_{b}", **mod.mcnemar(paired), **mod.bootstrap_delta(sources[a], sources[b], ids, 10000, 42)})
        transitions.extend(paired)
    write_csv(OUT / "analysis/aggregation_significance_tests.csv", significance)
    write_csv(OUT / "analysis/hierarchical_error_propagation.csv", transitions)

    for filename, comparisons in [
        ("rule_vs_llm_aggregation.csv", {"H1_vs_J1", "H4_vs_J5"}),
        ("rationale_ablation.csv", {"J1_vs_J2", "J4_vs_J5"}),
    ]:
        write_csv(OUT / "analysis" / filename, [r for r in significance if r["comparison"] in comparisons])
    maps = {name: mod.index(records) for name, records in sources.items()}
    parents = maps["L1"]
    accepted = {pid for pid, row in maps["H4"].items() if mod.prediction(row)}
    def fallback(primary):
        return {pid: row if mod.prediction(row := primary.get(pid, {})) else parents[pid] for pid in parents}

    safety = []
    for name in ["H4", "J5", "J6", "J7", "J8"]:
        for policy, records in [("abstain", maps[name]), ("L1_direct_fallback", fallback(maps[name]))]:
            for cohort, ids in [("all", set(parents)), ("accepted", accepted), ("rejected", set(parents) - accepted)]:
                cohort_rows = [records[pid] for pid in sorted(ids) if pid in records and mod.prediction(records[pid])]
                metrics = mod.metrics(cohort_rows)
                safety.append(dict(condition=name, policy=policy, cohort=cohort, total=len(ids),
                    predicted=len(cohort_rows), abstentions=len(ids)-len(cohort_rows),
                    accuracy_on_predicted=metrics["accuracy"], macro_f1_on_predicted=metrics["macro_f1"]))
    write_csv(OUT / "analysis/aggregation_safety_analysis.csv", safety)
    maps["v2_plurality"] = mod.index(json.loads((OUT / "ensembles/E1_v2_plurality.json").read_text()))
    maps["D2H_L1_fallback"] = fallback(maps["D2H"])
    ensemble_rows = []
    for names in [("L1","J5","v2_plurality"), ("L1","J6","D2H_L1_fallback"), ("L1","P2","J8")]:
        ids = sorted(pid for pid in parents if all(mod.prediction(maps[n].get(pid, {})) for n in names))
        if not ids:
            continue
        members = {n: maps[n] for n in names}
        votes = mod.plurality(members, ids)
        ensemble = mod.metrics(votes)
        baseline = {n: mod.metrics(mp.values(), ids)["macro_f1"] for n,mp in members.items()}
        best = max(baseline, key=baseline.get)
        base = [members[best][pid] for pid in ids]
        compare = mod.paired_rows(base, votes, best, "plurality")
        significance.append(dict(comparison=best+"_vs_"+"+".join(names), **mod.mcnemar(compare),
                                 **mod.bootstrap_delta(base, votes, ids)))
        ensemble_rows.append(dict(ensemble="+".join(names), level="cross_strategy", common_n=len(ids),
            accuracy=ensemble["accuracy"], macro_f1=ensemble["macro_f1"], strongest_constituent=best,
            strongest_macro_f1=baseline[best], delta_macro_f1=ensemble["macro_f1"]-baseline[best]))
    write_csv(OUT / "ensembles/hierarchical_majority_voting.csv", ensemble_rows)
    write_csv(OUT / "analysis/aggregation_significance_tests.csv", significance)
    status = {}
    for row in rows:
        name = row["condition"]
        expected = 223 if name in ("J4", "J5", "J6") else 349
        status[name] = dict(expected=expected, saved=row["saved"], valid=row["valid"],
                            status="complete" if row["valid"] == expected else "partial")
    mod.write_json(OUT / "analysis/j_execution_status.json", {"conditions": status})
    report = OUT / "analysis/llm_aggregation_report.md"
    report.write_text("# LLM Parent Aggregation Results\n\n" + "| Condition | N | Accuracy | Macro-F1 | Coverage | Invalid |\n|---|---:|---:|---:|---:|---:|\n" + "\n".join(f"| {r['condition']} | {r['n']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['coverage']:.3f} | {r['invalid_or_missing']} |" for r in rows) + "\n\nAccuracy and macro-F1 use valid predictions. Coverage uses the eligible cohort. Archived token, cost, and latency totals exclude missing raw responses.\n\nJ1–J3 use gold H1 subclaims and shared parent Top-5 evidence. J4–J6 use accepted H4 subclaims with per-child Top-5 retrieval. J7–J8 retain those records for accepted parents and use shared parent Top-5 evidence for reconstructed rejected decompositions. Differences between accepted and rejected cohorts therefore also reflect different child retrieval policies. Each base evidence-aware judge sees the sentences supplied to each child, including repeats.\n", encoding="utf-8")
    with report.open("a", encoding="utf-8") as f:
        f.write("\n## Paired comparisons\n\n| Comparison | Common valid parents | Macro-F1 change | Paired 95% CI | Exact McNemar p |\n|---|---:|---:|---:|---:|\n")
        for stat in significance:
            f.write(f"| {stat['comparison']} | {stat['n']} | {stat['delta_macro_f1']:+.3f} | "
                    f"[{stat['ci95_low']:+.3f}, {stat['ci95_high']:+.3f}] | {stat['mcnemar_exact_p']:.3f} |\n")
        f.write("\n## Coverage and recovery\n\n"
                "The gated automated conditions cover 223 of 349 development parents. "
                "The remaining 126 were intentionally rejected by the original H4 gate. "
                "Some earlier judge verdicts were recovered by parent ID from a paired-results export. "
                "Their raw judge responses and token usage are unavailable.\n\n")
        f.write("An accepted parent can reuse its gated verdict when the gate is removed. "
                "Agreement on that subset partly follows from the design. "
                "The rejected subset measures the additional coverage.\n\n")
        for name in ("J7", "J8"):
            uncertain = [r for r in runs[name] if r.get("recovery_source") and r["parent_id"] not in accepted]
            kept = [r for r in runs[name] if r not in uncertain and mod.prediction(r)]
            scores = mod.metrics(kept)
            f.write(f"- {name} includes {len(uncertain)} recovered verdicts on rejected decompositions "
                    f"whose original child inputs cannot be verified. This condition reused {sum(bool(r.get('reused_from_condition')) for r in runs[name])} accepted-parent verdicts from its gated counterpart. Excluding the unverifiable rejected cases leaves "
                    f"{len(kept)} predictions with macro-F1 {scores['macro_f1']:.3f}.\n")
        f.write("\n## Cross-strategy votes\n\n| Members | Common parents | Macro-F1 | Strongest constituent | Difference |\n|---|---:|---:|---|---:|\n")
        for e in ensemble_rows:
            f.write(f"| {e['ensemble']} | {e['common_n']} | {e['macro_f1']:.3f} | {e['strongest_constituent']} | {e['delta_macro_f1']:+.3f} |\n")
        f.write("\n## Reviewed H4 and J5 disagreements\n\n"
                "On dev00219 the decomposition retained only the commercial success of *Contagion*. "
                "J5 explicitly identified the omitted assertion about David Denby praising Winslet. "
                "Its partially supported verdict matched the parent annotation. H4 predicted supported.\n\n"
                "On dev00504 a child verifier gave partial credit for identifying one of two named rowers. "
                "H4 predicted partially supported, matching the annotation. J5 discounted this detail "
                "and predicted not supported. The saved rationale documents the override. "
                "Attributing the original error to retrieval would require a separate source review.\n\n"
                "On dev03128, child verifier and J5 both inferred governance by Haryana from sentence 7, "
                "which locates the village in Karnal district, Haryana. Sentence 15 describes the elected "
                "Sarpanch. The same jurisdiction inference appears in both rationales, and the final "
                "supported verdict exceeds the partially supported annotation. The text verifies propagation "
                "of the inference. It does not establish that the inference alone caused the error.\n\n"
                "On dev00288, J7 accepted partial support for a claim about Jehad’s death. J8 inspected "
                "sentence 32 and explained that its account of police firing during anti-Ershad protests "
                "does not identify Jehad, the date, or the alleged intersection. Its not-supported verdict "
                "matched the annotation.\n")


if __name__ == "__main__":
    main()
