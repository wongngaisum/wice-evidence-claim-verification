#!/usr/bin/env python3
"""Compare H1 vs H2 on paired parent rows: classification, agreement, McNemar, retrieval."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import LABELS, read_jsonl, write_json


def load_canonical(path: Path) -> dict[str, dict]:
    return {r["parent_id"]: r for r in read_jsonl(path)}


def per_class_f1(y_true: list[str], y_pred: list[str], label: str) -> dict:
    tp = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        if p == label and t == label:
            tp += 1
        elif p == label and t != label:
            fp += 1
        elif p != label and t == label:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    support = sum(1 for t in y_true if t == label)
    return {
        "label": label,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "support": support,
    }


def classification_block(y_true: list[str], y_pred: list[str]) -> dict:
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p and p is not None)
    valid = sum(1 for p in y_pred if p is not None)
    per_class = [per_class_f1(y_true, y_pred, lab) for lab in LABELS]
    macro_f1 = sum(x["f1"] for x in per_class) / len(per_class) if per_class else 0.0
    return {
        "n_parents": len(y_true),
        "n_with_prediction": valid,
        "accuracy": round(correct / valid, 4) if valid else None,
        "correct": correct,
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_class,
    }


def paired_correctness(h1_ok: list[bool], h2_ok: list[bool]) -> dict:
    both = h1_only = h2_only = neither = 0
    for a, b in zip(h1_ok, h2_ok):
        if a and b:
            both += 1
        elif a and not b:
            h1_only += 1
        elif not a and b:
            h2_only += 1
        else:
            neither += 1
    return {
        "both_correct": both,
        "only_h1_correct": h1_only,
        "only_h2_correct": h2_only,
        "both_wrong": neither,
        "n": len(h1_ok),
    }


def mcnemar(h1_ok: list[bool], h2_ok: list[bool]) -> dict:
    """Discordant pairs: b = H1 correct & H2 wrong; c = H1 wrong & H2 correct."""
    b = sum(1 for a, z in zip(h1_ok, h2_ok) if a and not z)
    c = sum(1 for a, z in zip(h1_ok, h2_ok) if not a and z)
    n = b + c
    chi2_cc = None
    if n > 0:
        chi2_cc = (abs(b - c) - 1) ** 2 / n
    p_exact = None
    if n > 0:
        # two-sided exact: 2 * min(P(X<=min(b,c)), P(X>=max(b,c))) capped at 1
        k = min(b, c)
        tail_low = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
        p_exact = min(1.0, 2 * tail_low)
    return {
        "discordant_b_h1_only": b,
        "discordant_c_h2_only": c,
        "n_discordant": n,
        "chi_square_continuity_correction": round(chi2_cc, 4) if chi2_cc is not None else None,
        "p_value_exact_two_sided": round(p_exact, 4) if p_exact is not None else None,
        "interpretation_note": "n=25 yields very low power; treat as exploratory.",
    }


def gold_supporting_ids(child_gold: dict) -> set[int]:
    ids: set[int] = set()
    for group in child_gold.get("supporting_sentences") or []:
        for sid in group:
            ids.add(int(sid))
    return ids


def recall_at_k(presented: list[int], gold_ids: set[int], k: int = 5) -> float | None:
    if not gold_ids:
        return None
    top = set(presented[:k])
    return len(gold_ids & top) / len(gold_ids)


def child_by_id(row: dict) -> dict[str, dict]:
    return {c["child_id"]: c for c in row.get("children") or []}


def retrieval_summary(
    h1: dict[str, dict],
    h2: dict[str, dict],
    gold_children: dict,
    k: int = 5,
) -> dict:
    h1_recalls: list[float] = []
    h2_recalls: list[float] = []
    paired_delta: list[float] = []
    eligible = 0
    for pid in sorted(h1):
        if pid not in h2:
            continue
        gkids = {c["child_id"]: c for c in gold_children[pid]}
        c1 = child_by_id(h1[pid])
        c2 = child_by_id(h2[pid])
        for cid, gch in gkids.items():
            gold_ids = gold_supporting_ids(gch)
            if not gold_ids:
                continue
            eligible += 1
            r1 = recall_at_k(c1[cid]["evidence_ids_presented"], gold_ids, k)
            r2 = recall_at_k(c2[cid]["evidence_ids_presented"], gold_ids, k)
            assert r1 is not None and r2 is not None
            h1_recalls.append(r1)
            h2_recalls.append(r2)
            paired_delta.append(r2 - r1)

    def agg(xs: list[float]) -> dict:
        if not xs:
            return {"mean": None, "median": None, "full_recall_rate": None}
        xs_sorted = sorted(xs)
        med = xs_sorted[len(xs_sorted) // 2]
        return {
            "mean": round(sum(xs) / len(xs), 4),
            "median": round(med, 4),
            "full_recall_rate": round(sum(1 for x in xs if x >= 1.0 - 1e-9) / len(xs), 4),
        }

    return {
        "definition": (
            f"Per child with ≥1 gold supporting sentence id: |gold ∩ top{k}| / |gold|"
        ),
        "n_children_eligible": eligible,
        "k": k,
        "h1": agg(h1_recalls),
        "h2": agg(h2_recalls),
        "paired_mean_delta_h2_minus_h1": round(sum(paired_delta) / len(paired_delta), 4)
        if paired_delta
        else None,
    }


def disagreement_analysis(
    parent_ids: list[str],
    h1: dict[str, dict],
    h2: dict[str, dict],
    parents: dict[str, dict],
    gold_children: dict,
    k: int = 5,
) -> list[dict]:
    out = []
    for pid in parent_ids:
        gkids = {c["child_id"]: c for c in gold_children[pid]}
        c1 = child_by_id(h1[pid])
        c2 = child_by_id(h2[pid])
        children = []
        for cid in sorted(gkids):
            gch = gkids[cid]
            gold_ids = sorted(gold_supporting_ids(gch))
            block = {}
            for tag, cmap in [("h1", c1), ("h2", c2)]:
                ch = cmap[cid]
                pres = ch.get("evidence_ids_presented") or []
                block[tag] = {
                    "prediction": ch.get("prediction"),
                    "evidence_ids_presented": pres,
                    "recall_at_5": recall_at_k(pres, set(gold_ids), k),
                }
            ov1, ov2 = set(block["h1"]["evidence_ids_presented"]), set(
                block["h2"]["evidence_ids_presented"]
            )
            union = ov1 | ov2
            jaccard = len(ov1 & ov2) / len(union) if union else None
            children.append(
                {
                    "child_id": cid,
                    "text": gch.get("text"),
                    "gold_child": gch.get("gold_label"),
                    "gold_supporting_evidence_ids": gold_ids,
                    "h1": block["h1"],
                    "h2": block["h2"],
                    "prediction_changed": block["h1"]["prediction"] != block["h2"]["prediction"],
                    "retrieval_set_jaccard": round(jaccard, 4) if jaccard is not None else None,
                }
            )
        out.append(
            {
                "parent_id": pid,
                "parent_claim": parents[pid].get("claim"),
                "gold_parent": h1[pid]["gold_label_eval_only"],
                "h1_parent_prediction": h1[pid].get("parent_prediction"),
                "h2_parent_prediction": h2[pid].get("parent_prediction"),
                "h1_parent_correct": h1[pid].get("parent_prediction")
                == h1[pid]["gold_label_eval_only"],
                "h2_parent_correct": h2[pid].get("parent_prediction")
                == h2[pid]["gold_label_eval_only"],
                "children": children,
            }
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="pilot_v25", help="suffix in canonical filenames")
    p.add_argument(
        "--h1",
        type=Path,
        default=None,
        help="override H1 canonical jsonl",
    )
    p.add_argument(
        "--h2",
        type=Path,
        default=None,
        help="override H2 canonical jsonl",
    )
    args = p.parse_args()
    raw = S / "results/raw"
    h1_path = args.h1 or raw / f"H1_openrouter_{args.tag}_canonical.jsonl"
    h2_path = args.h2 or raw / f"H2_openrouter_{args.tag}_canonical.jsonl"
    if not h1_path.exists() or not h2_path.exists():
        raise SystemExit(f"Missing canonical: {h1_path} or {h2_path}")

    h1 = load_canonical(h1_path)
    h2 = load_canonical(h2_path)
    parents = {r["parent_id"]: r for r in read_jsonl(S / "data/parents_dev.jsonl")}
    gold_children = json.loads((S / "data/gold_children_dev.json").read_text())

    pids = sorted(set(h1) & set(h2))
    if len(pids) != len(h1) or len(pids) != len(h2):
        print("warning: parent id sets differ; intersecting", file=sys.stderr)

    y_gold = [h1[p]["gold_label_eval_only"] for p in pids]
    y_h1 = [h1[p].get("parent_prediction") for p in pids]
    y_h2 = [h2[p].get("parent_prediction") for p in pids]

    h1_ok = [p is not None and p == t for p, t in zip(y_h1, y_gold)]
    h2_ok = [p is not None and p == t for p, t in zip(y_h2, y_gold)]

    agree_pred = sum(1 for p in pids if h1[p].get("parent_prediction") == h2[p].get("parent_prediction"))
    disagree_ids = [
        p
        for p in pids
        if h1[p].get("parent_prediction") != h2[p].get("parent_prediction")
    ]

    report = {
        "comparison_id": f"H1_vs_H2_{args.tag}",
        "n_parents_paired": len(pids),
        "parent_ids": pids,
        "sources": {"h1_canonical": str(h1_path), "h2_canonical": str(h2_path)},
        "classification": {
            "h1": classification_block(y_gold, y_h1),
            "h2": classification_block(y_gold, y_h2),
        },
        "agreement": {
            "parent_prediction_agreement_rate": round(agree_pred / len(pids), 4) if pids else None,
            "n_agree": agree_pred,
            "n_disagree": len(disagree_ids),
            "disagreement_parent_ids": disagree_ids,
        },
        "paired_correctness": paired_correctness(h1_ok, h2_ok),
        "mcnemar_parent_level": mcnemar(h1_ok, h2_ok),
        "retrieval_recall_at_5": retrieval_summary(h1, h2, gold_children),
        "disagreement_parent_analysis": disagreement_analysis(
            disagree_ids, h1, h2, parents, gold_children
        ),
        "caveats": [
            "Pilot n=25 is pipeline / directional only; full Dev (349) needed for retrieval conclusions.",
            "H1/H2 share parent set, verifier model, prompt, schema, aggregation, and generation settings.",
            "This report does not establish H1 superiority over H2; performances are close on this sample.",
        ],
        "next_step": {
            "action": "Run full Dev hierarchical with identical settings",
            "command_h1": "scripts/04_run_hierarchical.py --condition H1 --model <model> --full-dev",
            "command_h2": "scripts/04_run_hierarchical.py --condition H2 --model <model> --full-dev",
            "n_parents": 349,
        },
    }

    out = S / "results/metrics" / f"H1_H2_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Wrote", out)


if __name__ == "__main__":
    main()