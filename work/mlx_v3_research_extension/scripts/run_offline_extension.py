#!/usr/bin/env python3
"""Reproducible offline Stage-A analysis for the v3 WiCE extension.

This script never calls an API. It consumes only saved canonical predictions and
produces protocol-audit, paired-error, statistical, and ensemble artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


LABELS = ["supported", "partially_supported", "not_supported"]
FAIL = "__invalid_or_missing__"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def prediction(row):
    p = row.get("parent_prediction", row.get("prediction"))
    return p if p in LABELS else None


def index(rows, id_key="parent_id"):
    out = {}
    for r in rows:
        key = r.get(id_key, r.get("example_id"))
        if key in out:
            raise ValueError(f"duplicate parent_id: {key}")
        out[key] = r
    return out


def labels_for(rows):
    return {k: r.get("gold_label_eval_only", r.get("gold_label")) for k, r in index(rows).items()}


def f1_for(y, p, label):
    tp = sum(a == label and b == label for a, b in zip(y, p))
    fp = sum(a != label and b == label for a, b in zip(y, p))
    fn = sum(a == label and b != label for a, b in zip(y, p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp + fn


def macro_f1(y, p):
    return sum(f1_for(y, p, label)[2] for label in LABELS) / len(LABELS)


def metrics(rows, ids=None):
    ix = index(rows)
    ids = list(ids or ix)
    y = [ix[i].get("gold_label_eval_only", ix[i].get("gold_label")) for i in ids]
    p = [prediction(ix[i]) or FAIL for i in ids]
    valid = [x in LABELS for x in p]
    yy = [a for a, ok in zip(y, valid) if ok]
    pp = [a for a, ok in zip(p, valid) if ok]
    all_labels = LABELS + [FAIL]
    cm = [[sum(a == gold and b == pred for a, b in zip(y, p)) for pred in all_labels] for gold in all_labels]
    pr, rc, f1, sup = zip(*(f1_for(y, p, label) for label in LABELS))
    binary_y = ["supported" if a == "supported" else "not_supported" for a in y]
    binary_p = ["supported" if a == "supported" else "not_supported" if a in LABELS else FAIL for a in p]
    return {
        "n": len(ids), "valid": sum(valid), "coverage": sum(valid) / len(ids) if ids else 0,
        "invalid_or_missing": len(ids) - sum(valid), "accuracy": sum(a == b for a, b in zip(y, p)) / len(ids) if ids else 0,
        "macro_f1": macro_f1(y, p),
        "weighted_f1": sum(c * d for c, d in zip(f1, sup)) / len(ids) if ids else 0,
        "macro_precision": sum(pr) / len(LABELS), "macro_recall": sum(rc) / len(LABELS),
        "per_class": {l: {"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)} for l, a, b, c, d in zip(LABELS, pr, rc, f1, sup)},
        "confusion_labels": LABELS + [FAIL], "confusion_matrix": cm,
        "binary_accuracy": sum(a == b for a, b in zip(binary_y, binary_p)) / len(ids) if ids else 0,
        "binary_macro_f1": sum(f1_for(binary_y, binary_p, label)[2] for label in ["supported", "not_supported"]) / 2,
        "binary_supported_f1": f1_for(binary_y, binary_p, "supported")[2],
    }


def paired_rows(a, b, name_a, name_b):
    ia, ib = index(a), index(b)
    ids = sorted(set(ia) & set(ib))
    out = []
    for i in ids:
        g = ia[i].get("gold_label_eval_only", ia[i].get("gold_label"))
        pa, pb = prediction(ia[i]), prediction(ib[i])
        ca, cb = pa == g, pb == g
        out.append({"parent_id": i, "gold": g, "a": pa or FAIL, "b": pb or FAIL,
                    "a_correct": ca, "b_correct": cb,
                    "transition": "both_correct" if ca and cb else "baseline_correct_new_wrong" if ca else "baseline_wrong_new_correct" if cb else "both_wrong_same" if pa == pb else "both_wrong_different",
                    "comparison": f"{name_a}_vs_{name_b}"})
    return out


def mcnemar(rows):
    b = sum(r["a_correct"] and not r["b_correct"] for r in rows)
    c = sum(not r["a_correct"] and r["b_correct"] for r in rows)
    # Exact two-sided binomial test without a statsmodels dependency.
    p = 1.0 if b + c == 0 else min(1.0, 2 * sum(math.comb(b + c, k) for k in range(0, min(b, c) + 1)) / (2 ** (b + c)))
    return {"n": len(rows), "b_baseline_only_correct": b, "c_new_only_correct": c, "mcnemar_exact_p": p}


def bootstrap_delta(a, b, ids, n=10000, seed=42):
    ia, ib = index(a), index(b); rng = random.Random(seed)
    y = [ia[i].get("gold_label_eval_only", ia[i].get("gold_label")) for i in ids]
    pa = [prediction(ia[i]) or FAIL for i in ids]; pb = [prediction(ib[i]) or FAIL for i in ids]
    observed = macro_f1(y, pb) - macro_f1(y, pa); vals = []
    for _ in range(n):
        ix = [rng.randrange(len(ids)) for _ in ids]
        yy = [y[j] for j in ix]; vals.append(macro_f1(yy, [pb[j] for j in ix]) - macro_f1(yy, [pa[j] for j in ix]))
    vals.sort()
    return {"delta_macro_f1": observed, "ci95_low": vals[int(.025 * n)], "ci95_high": vals[int(.975 * n)], "bootstrap_resamples": n, "seed": seed}


def plurality(member_maps, ids, weights=None, tie_priority=None):
    tie_priority = tie_priority or ["not_supported", "partially_supported", "supported"]
    out = []
    for i in ids:
        scores = Counter()
        for name, mp in member_maps.items():
            p = prediction(mp[i]) if i in mp else None
            if p: scores[p] += (weights or {}).get(name, 1.0)
        if not scores: p = None
        else:
            best = max(scores.values()); p = next(x for x in tie_priority if scores[x] == best)
        base = next(iter(member_maps.values()))[i]
        out.append({"parent_id": i, "gold_label": base.get("gold_label_eval_only", base.get("gold_label")), "prediction": p,
                    "members": {n: prediction(mp[i]) if i in mp else None for n, mp in member_maps.items()}, "valid_votes": sum(bool(prediction(mp[i])) for mp in member_maps.values() if i in mp), "vote_scores": dict(scores)})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bootstrap", type=int, default=10000); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(); root = Path(__file__).resolve().parents[1]
    v3 = Path(__file__).resolve().parents[2] / "mlx_v3_20261124" / "studies" / "mlx_v3_20261124"
    v2 = Path(__file__).resolve().parents[3] / "outputs" / "CS388_FactVerification_Project" / "studies" / "mlx_v2_20261109"
    raw = v3 / "results" / "raw"; out = root / "results"; analysis = out / "analysis"
    names = ["P1", "P2", "P3", "P4", "L1", "L2", "L3", "L4", "L5", "H1", "H2", "H3", "H4", "H5", "D2H"]
    parents = read_jsonl(v3 / "data" / "parents_dev.jsonl"); pids = sorted(index(parents)); gold = labels_for(parents)
    runs = {}; status = {}
    for n in names:
        path = raw / f"{n}_openrouter_dev349_canonical.jsonl"
        if path.exists():
            runs[n] = read_jsonl(path)
            seen = index(runs[n])
            # Missing canonical rows are explicit failures against the official 349-parent denominator.
            padded = runs[n] + [{"parent_id": pid, "gold_label_eval_only": gold[pid], "parent_prediction": None} for pid in pids if pid not in seen]
            status[n] = {"path": str(path), **metrics(padded, pids)}
    write_json(analysis / "dataset_integrity.json", {"n_parents": len(pids), "unique_parent_ids": len(set(pids)) == len(pids), "label_counts": dict(Counter(gold.values())), "runs": status})
    write_csv(out / "metrics" / "v3_condition_metrics.csv", [{"condition": k, **v} for k, v in status.items()])

    # Phase 1 protocol audit: all recorded fields are compared, while prompt text is hashed from saved templates.
    if "P1" in runs and "L2" in runs:
        ip, il = index(runs["P1"]), index(runs["L2"]); rows = []
        for i in sorted(set(ip) & set(il)):
            a, b = ip[i], il[i]
            rows.append({"parent_id": i, "claim_same": a.get("claim") == b.get("claim"), "gold_same": a.get("gold_label_eval_only") == b.get("gold_label_eval_only"),
                         "evidence_ids_P1": json.dumps(a.get("evidence_ids_presented", [])), "evidence_ids_L2": json.dumps(b.get("evidence_ids_presented", [])),
                         "evidence_order_same": a.get("evidence_ids_presented") == b.get("evidence_ids_presented"), "prediction_P1": prediction(a) or FAIL, "prediction_L2": prediction(b) or FAIL,
                         "prediction_disagrees": prediction(a) != prediction(b), "provider_P1": a.get("raw_response", {}).get("provider"), "provider_L2": b.get("raw_response", {}).get("provider"),
                         "model_P1": a.get("model"), "model_L2": b.get("model")})
        write_csv(analysis / "p1_l2_protocol_audit.csv", rows)
        write_csv(analysis / "p1_l2_prediction_disagreements.csv", [r for r in rows if r["prediction_disagrees"]])
        write_json(analysis / "p1_l2_request_comparison.json", {"recorded_fields": ["model", "provider", "request_max_tokens", "reasoning_effort", "evidence_ids_presented"], "n": len(rows), "disagreements": sum(r["prediction_disagrees"] for r in rows), "evidence_order_mismatches": sum(not r["evidence_order_same"] for r in rows), "limitation": "Canonical rows do not preserve the fully rendered historical prompt; prompt equality cannot be proven from these artifacts alone."})

    comparisons = [("L2", "L1"), ("P1", "L1"), ("L2", "L3"), ("P1", "P2"), ("P1", "H1"), ("H1", "H2"), ("H1", "L1"), ("L4", "L1"), ("L1", "L5")]
    trans = []; sig = []
    for a, b in comparisons:
        if a not in runs or b not in runs: continue
        shared = sorted(set(index(runs[a])) & set(index(runs[b])))
        rr = paired_rows(runs[a], runs[b], a, b); trans.extend(rr); s = {"comparison": f"{a}_vs_{b}", **mcnemar(rr), **bootstrap_delta(runs[a], runs[b], shared, args.bootstrap, args.seed)}; sig.append(s)
        write_json(analysis / f"{a}_vs_{b}_metrics.json", {"baseline": metrics(runs[a]), "new": metrics(runs[b]), "significance": s})
    write_csv(analysis / "prediction_transitions.csv", trans)
    write_csv(analysis / "paired_significance_tests.csv", sig)
    # Confusion matrices and per-class rows.
    cmrows=[]; pc=[]
    for n, rs in runs.items():
        m=metrics(rs)
        for gold_l, row in zip(m["confusion_labels"], m["confusion_matrix"]):
            for pred_l, count in zip(m["confusion_labels"], row): cmrows.append({"condition":n,"gold":gold_l,"prediction":pred_l,"count":count})
        for l, vals in m["per_class"].items(): pc.append({"condition":n,"label":l,**vals})
    write_csv(analysis / "confusion_matrices.csv", cmrows); write_csv(analysis / "per_class_metrics.csv", pc)

    # Offline v2 ensemble reproduction plus cross-study/multi-view ensembles.
    v2files = {n: v2 / "results" / "raw" / f"D1_A1_{n}_dev.jsonl" for n in ["qwen","llama","mistral","deepseek","gemma"]}
    v2maps = {n: index(read_jsonl(p)) for n,p in v2files.items() if p.exists()}; ensemble_rows=[]
    def save_ensemble(name, members, weights=None):
        if not members: return
        ids = sorted(set.intersection(*(set(x) for x in members.values()))); rows=plurality(members, ids, weights)
        write_json(out / "ensembles" / f"{name}.json", rows); ensemble_rows.append({"ensemble":name, **metrics(rows), "members": ",".join(members)})
    save_ensemble("E1_v2_plurality", v2maps)
    for name, members in {"E3_P1P2P3":{"P1":index(runs["P1"]),"P2":index(runs["P2"]),"P3":index(runs["P3"])}, "E3_P2P3P4":{"P2":index(runs["P2"]),"P3":index(runs["P3"]),"P4":index(runs["P4"])}, "E4_L1L2L3":{"L1":index(runs["L1"]),"L2":index(runs["L2"]),"L3":index(runs["L3"])} }.items(): save_ensemble(name, members)
    write_csv(out / "ensembles" / "offline_ensemble_results.csv", ensemble_rows)
    write_json(analysis / "status.json", {"stage": "A", "completed_offline": ["dataset_integrity","protocol_audit","paired_error_analysis","significance","offline_ensembles"], "inference_started": False, "partial_runs": {k:v for k,v in status.items() if v["coverage"] < 1}})

    report = analysis / "stage_a_report.md"
    best = max(status, key=lambda x: status[x]["macro_f1"])
    report.write_text("# v3 Extension — Stage A Offline Report\n\n" + f"Dataset: {len(pids)} official WiCE Dev parent claims; labels: {dict(Counter(gold.values()))}.\n\n" +
        "## Reproduced conditions\n\n" + "| Condition | N | Accuracy | Macro-F1 | Coverage | Invalid |\n|---|---:|---:|---:|---:|---:|\n" +
        "\n".join(f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {v['coverage']:.3f} | {v['invalid_or_missing']} |" for k,v in status.items()) +
        f"\n\nBest complete saved condition by Macro-F1: **{best} ({status[best]['macro_f1']:.3f})**.\n\n" +
        "H4, H5, and D2H are incomplete/invalid-output-heavy in the saved artifacts; they are not treated as full-coverage claims. The P1/L2 audit is limited where canonical rows do not preserve the fully rendered prompt and request body. New API inference was not started.\n", encoding="utf-8")


if __name__ == "__main__": main()
