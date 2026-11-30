"""Three-class WiCE → binary collapse and sklearn metrics (missing preds excluded)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import LABELS, read_jsonl

BINARY_LABELS = ["supported", "not_supported"]

WICE_TO_BINARY = {
    "supported": "supported",
    "partially_supported": "not_supported",
    "not_supported": "not_supported",
}


def wice_to_binary(label: str | None) -> str | None:
    if label is None:
        return None
    if label not in WICE_TO_BINARY:
        raise ValueError(f"unknown WiCE label: {label!r}")
    return WICE_TO_BINARY[label]


def load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    """Load parent-level rows; preserve original gold and prediction fields."""
    rows: list[dict[str, Any]] = []
    for r in read_jsonl(path):
        pid = r.get("parent_id") or r.get("example_id") or r.get("id")
        gold = (
            r.get("gold_label_eval_only")
            or r.get("gold_label")
            or r.get("label")
        )
        pred = r.get("parent_prediction")
        if pred is None:
            pred = r.get("prediction")
        rows.append(
            {
                "parent_id": pid,
                "gold_label_wice": gold,
                "prediction_wice": pred,
                "aggregation_skipped_reason": r.get("aggregation_skipped_reason"),
                "source_row_keys": sorted(r.keys()),
            }
        )
    return rows


def valid_eval_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parents with non-null prediction and gold in LABELS."""
    stats = {
        "total_parents": len(rows),
        "valid": 0,
        "excluded_missing_prediction": 0,
        "excluded_missing_gold": 0,
        "excluded_invalid_gold": 0,
        "excluded_missing_parent_id": 0,
    }
    out: list[dict[str, Any]] = []
    for r in rows:
        if not r.get("parent_id"):
            stats["excluded_missing_parent_id"] += 1
            continue
        gold = r.get("gold_label_wice")
        pred = r.get("prediction_wice")
        if pred is None:
            stats["excluded_missing_prediction"] += 1
            continue
        if gold is None:
            stats["excluded_missing_gold"] += 1
            continue
        if gold not in LABELS:
            stats["excluded_invalid_gold"] += 1
            continue
        if pred not in LABELS:
            stats.setdefault("excluded_invalid_prediction", 0)
            stats["excluded_invalid_prediction"] += 1
            continue
        stats["valid"] += 1
        out.append(r)
    stats["prediction_coverage"] = (
        round(stats["valid"] / stats["total_parents"], 4) if stats["total_parents"] else None
    )
    return out, stats


def _per_class_report(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> list[dict[str, Any]]:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return [
        {
            "label": lab,
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, lab in enumerate(labels)
    ]


def classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> dict[str, Any]:
    if not y_true:
        return {
            "label_order": labels,
            "n_evaluated": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "per_class": [
                {
                    "label": lab,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "support": 0,
                }
                for lab in labels
            ],
            "confusion_matrix": [[0 for _ in labels] for _ in labels],
        }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    macro_p = float(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    macro_r = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    return {
        "label_order": labels,
        "n_evaluated": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(macro_p, 4),
        "recall": round(macro_r, 4),
        "f1": round(macro_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": _per_class_report(y_true, y_pred, labels),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_condition(rows: list[dict[str, Any]], condition: str, source: str) -> dict[str, Any]:
    valid, coverage = valid_eval_rows(rows)
    y_gold_3 = [r["gold_label_wice"] for r in valid]
    y_pred_3 = [r["prediction_wice"] for r in valid]
    y_gold_bin = [wice_to_binary(g) for g in y_gold_3]
    y_pred_bin = [wice_to_binary(p) for p in y_pred_3]
    assert all(x is not None for x in y_gold_bin + y_pred_bin)

    parent_ids = [r["parent_id"] for r in valid]
    three_m = classification_metrics(y_gold_3, y_pred_3, LABELS)
    bin_m = classification_metrics(y_gold_bin, y_pred_bin, BINARY_LABELS)  # type: ignore[arg-type]
    return {
        "condition": condition,
        "source": source,
        "parent_ids_evaluated": parent_ids,
        "coverage": coverage,
        "binary_mapping": dict(WICE_TO_BINARY),
        "three_class": three_m,
        "binary": bin_m,
        "binary_classification": {
            "accuracy": bin_m["accuracy"],
            "precision": bin_m["precision"],
            "recall": bin_m["recall"],
            "f1": bin_m["f1"],
            "macro_f1": bin_m["macro_f1"],
            "macro_precision": bin_m["macro_precision"],
            "macro_recall": bin_m["macro_recall"],
            "per_class": bin_m["per_class"],
            "confusion_matrix": bin_m["confusion_matrix"],
            "label_order": bin_m["label_order"],
            "n_evaluated": bin_m["n_evaluated"],
        },
        "labels_preserved_note": "Original WiCE gold_label and parent_prediction unchanged in source files; metrics use filtered valid rows only.",
    }


def paired_conditions(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    name_a: str,
    name_b: str,
) -> dict[str, Any]:
    """Paired metrics on intersection of valid parent IDs (same IDs for 3-class and binary each side)."""
    ids_a = set(eval_a["parent_ids_evaluated"])
    ids_b = set(eval_b["parent_ids_evaluated"])
    shared = sorted(ids_a & ids_b)
    if not shared:
        return {"n_paired": 0, "parent_ids": []}

    def rows_for(eval_d: dict[str, Any], source_rows: list[dict]) -> tuple[list[str], list[str], list[str], list[str]]:
        by_id = {r["parent_id"]: r for r in source_rows}
        g3, p3, gb, pb = [], [], [], []
        for pid in shared:
            r = by_id[pid]
            g3.append(r["gold_label_wice"])
            p3.append(r["prediction_wice"])
            gb.append(wice_to_binary(g3[-1]))  # type: ignore[arg-type]
            pb.append(wice_to_binary(p3[-1]))  # type: ignore[arg-type]
        return g3, p3, gb, pb

    return {
        "comparison_id": f"{name_a}_vs_{name_b}_paired_valid",
        "n_paired": len(shared),
        "parent_ids": shared,
        name_a: {"three_class_n": len(shared), "binary_n": len(shared)},
        name_b: {"three_class_n": len(shared), "binary_n": len(shared)},
    }


def comparison_csv_rows(condition_results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Flat rows for CSV export."""
    out: list[dict[str, Any]] = []
    for cond, block in condition_results.items():
        cov = block["coverage"]
        for task in ("three_class", "binary"):
            m = block[task]
            out.append(
                {
                    "condition": cond,
                    "task": task,
                    "source": block["source"],
                    "total_parents": cov["total_parents"],
                    "n_evaluated": m["n_evaluated"],
                    "prediction_coverage": cov["prediction_coverage"],
                    "excluded_missing_prediction": cov["excluded_missing_prediction"],
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "macro_f1": m["macro_f1"],
                }
            )
            for pc in m["per_class"]:
                out.append(
                    {
                        "condition": cond,
                        "task": task,
                        "metric_row": "per_class",
                        "class": pc["label"],
                        "precision": pc["precision"],
                        "recall": pc["recall"],
                        "f1": pc["f1"],
                        "support": pc["support"],
                    }
                )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)