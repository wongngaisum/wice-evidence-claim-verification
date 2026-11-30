#!/usr/bin/env python3
"""Summarize P / H / L / D2H canonical JSONL: coverage, accuracy, macro-F1 (no API).

Null parent_prediction rows are excluded from classification metrics (never imputed).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import LABELS, read_jsonl, write_json

DEFAULT_CONDITIONS = [
    "P1",
    "P2",
    "P3",
    "P4",
    "H1",
    "H2",
    "H3",
    "H4",
    "H5",
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
    "D2H",
]

EXPECTED_PARENTS = 349


def canonical_path(condition: str, tag: str) -> Path:
    return S / "results/raw" / f"{condition}_openrouter_{tag}_canonical.jsonl"


def summarize_file(path: Path, condition: str, expected: int) -> dict:
    if not path.exists():
        return {
            "condition": condition,
            "source": str(path),
            "status": "missing",
            "n_rows": 0,
            "n_with_prediction": 0,
            "n_null": 0,
            "expected_parents": expected,
            "coverage": None,
            "accuracy": None,
            "macro_f1": None,
            "per_class_f1_supported": None,
            "per_class_f1_partially_supported": None,
            "per_class_f1_not_supported": None,
            "note": "canonical file not found",
        }

    rows = list(read_jsonl(path))
    gold: list[str] = []
    pred: list[str] = []
    null = 0
    skip_reasons: dict[str, int] = {}
    for r in rows:
        p = r.get("parent_prediction")
        g = r.get("gold_label_eval_only")
        if p is None:
            null += 1
            reason = r.get("aggregation_skipped_reason") or "null_unknown"
            key = reason.split(":")[0]
            skip_reasons[key] = skip_reasons.get(key, 0) + 1
            continue
        if g is None or g not in LABELS or p not in LABELS:
            null += 1
            skip_reasons["invalid_label"] = skip_reasons.get("invalid_label", 0) + 1
            continue
        gold.append(g)
        pred.append(p)

    n_rows = len(rows)
    n_pred = len(pred)
    coverage = round(n_pred / expected, 4) if expected else None

    out: dict = {
        "condition": condition,
        "source": str(path.resolve()),
        "status": "ok" if n_pred > 0 else "no_predictions",
        "n_rows": n_rows,
        "n_with_prediction": n_pred,
        "n_null": null,
        "expected_parents": expected,
        "coverage": coverage,
        "coverage_note": f"{n_pred}/{expected}",
        "skip_reasons": skip_reasons or None,
        "accuracy": None,
        "macro_f1": None,
        "per_class_f1_supported": None,
        "per_class_f1_partially_supported": None,
        "per_class_f1_not_supported": None,
        "metrics_on": "rows_with_non_null_parent_prediction_only",
    }
    if not pred:
        return out

    per = precision_recall_fscore_support(
        gold, pred, labels=LABELS, zero_division=0
    )
    f1s = per[2]
    out["accuracy"] = round(float(accuracy_score(gold, pred)), 4)
    out["macro_f1"] = round(
        float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)),
        4,
    )
    out["per_class_f1_supported"] = round(float(f1s[0]), 4)
    out["per_class_f1_partially_supported"] = round(float(f1s[1]), 4)
    out["per_class_f1_not_supported"] = round(float(f1s[2]), 4)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "condition",
        "status",
        "n_rows",
        "n_with_prediction",
        "n_null",
        "expected_parents",
        "coverage",
        "coverage_note",
        "accuracy",
        "macro_f1",
        "per_class_f1_supported",
        "per_class_f1_partially_supported",
        "per_class_f1_not_supported",
        "source",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Table of accuracy / macro-F1 / coverage for all P/H/L/D2H canonicals."
    )
    p.add_argument("--tag", default="dev349", help="Canonical suffix (default: dev349)")
    p.add_argument(
        "--expected",
        type=int,
        default=EXPECTED_PARENTS,
        help="Denominator for coverage (default: 349)",
    )
    p.add_argument(
        "--conditions",
        nargs="*",
        default=DEFAULT_CONDITIONS,
        help="Condition ids (default: P1–P4 H1–H5 L1–L5 D2H)",
    )
    p.add_argument("--out-csv", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    summaries = []
    for cond in args.conditions:
        path = canonical_path(cond, args.tag)
        summaries.append(summarize_file(path, cond, args.expected))

    report = {
        "tag": args.tag,
        "expected_parents": args.expected,
        "label_order": LABELS,
        "metric_policy": "Exclude null parent_prediction; never impute as a class.",
        "conditions": summaries,
    }

    out_csv = args.out_csv or (S / f"results/metrics/all_conditions_summary_{args.tag}.csv")
    out_json = args.out_json or (S / f"results/metrics/all_conditions_summary_{args.tag}.json")
    write_csv(out_csv, summaries)
    write_json(out_json, report)

    print(f"{'cond':4} {'n_pred':>7} {'cov':>7} {'acc':>7} {'macroF1':>8} status")
    for s in summaries:
        cov = s["coverage"] if s["coverage"] is not None else "-"
        acc = s["accuracy"] if s["accuracy"] is not None else "-"
        mf1 = s["macro_f1"] if s["macro_f1"] is not None else "-"
        print(
            f"{s['condition']:4} {s['n_with_prediction']:7} {str(cov):>7} "
            f"{str(acc):>7} {str(mf1):>8} {s['status']}"
        )
    print("Wrote", out_csv)
    print("Wrote", out_json)


if __name__ == "__main__":
    main()
