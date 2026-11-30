#!/usr/bin/env python3
"""Evaluate WiCE three-class predictions as binary (PS → not_supported) with side-by-side metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import write_json
from binary_eval import (
    comparison_csv_rows,
    evaluate_condition,
    load_prediction_rows,
    paired_conditions,
    write_csv,
)


def main():
    p = argparse.ArgumentParser(description="Binary collapse metrics for H1/H2 (and optional v2) canonical JSONL.")
    p.add_argument(
        "--h1",
        type=Path,
        default=S / "results/raw/H1_openrouter_dev349_canonical.jsonl",
    )
    p.add_argument(
        "--h2",
        type=Path,
        default=S / "results/raw/H2_openrouter_dev349_canonical.jsonl",
    )
    p.add_argument(
        "--v2",
        type=Path,
        action="append",
        default=[],
        help="Optional v2 or other JSONL; stem used as condition name unless --v2-name given.",
    )
    p.add_argument(
        "--v2-name",
        action="append",
        default=[],
        help="Condition label for each --v2 file (same order).",
    )
    p.add_argument(
        "--tag",
        default="dev349",
        help="Suffix for default output filenames (e.g. dev349, pilot_v25).",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=None,
    )
    args = p.parse_args()

    sources: list[tuple[str, Path]] = [("H1", args.h1), ("H2", args.h2)]
    for i, vpath in enumerate(args.v2):
        if not vpath.exists():
            raise SystemExit(f"Missing --v2 {vpath}")
        name = args.v2_name[i] if i < len(args.v2_name) else vpath.stem
        sources.append((name, vpath))

    condition_results: dict[str, dict] = {}
    raw_by_condition: dict[str, list] = {}

    for cond, path in sources:
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        rows = load_prediction_rows(path)
        raw_by_condition[cond] = rows
        condition_results[cond] = evaluate_condition(rows, cond, str(path.resolve()))

    report: dict = {
        "evaluation_id": f"wice_binary_{args.tag}",
        "binary_mapping": {
            "supported": "supported",
            "partially_supported": "not_supported",
            "not_supported": "not_supported",
        },
        "three_class_label_order": ["supported", "partially_supported", "not_supported"],
        "binary_label_order": ["supported", "not_supported"],
        "conditions": condition_results,
    }

    if "H1" in condition_results and "H2" in condition_results:
        h1 = condition_results["H1"]
        h2 = condition_results["H2"]
        shared = sorted(
            set(h1["parent_ids_evaluated"]) & set(h2["parent_ids_evaluated"])
        )
        by_h1 = {r["parent_id"]: r for r in raw_by_condition["H1"]}
        by_h2 = {r["parent_id"]: r for r in raw_by_condition["H2"]}
        from binary_eval import BINARY_LABELS, LABELS, classification_metrics, wice_to_binary

        y_gold = [by_h1[p]["gold_label_wice"] for p in shared]
        y_h1 = [by_h1[p]["prediction_wice"] for p in shared]
        y_h2 = [by_h2[p]["prediction_wice"] for p in shared]
        y_gold_bin = [wice_to_binary(g) for g in y_gold]
        y_h1_bin = [wice_to_binary(x) for x in y_h1]
        y_h2_bin = [wice_to_binary(x) for x in y_h2]
        report["paired_h1_h2"] = {
            "n_paired_parents": len(shared),
            "parent_ids": shared,
            "note": "Same parent set for three-class and binary metrics per condition.",
            "h1_three_class": classification_metrics(y_gold, y_h1, LABELS),
            "h2_three_class": classification_metrics(y_gold, y_h2, LABELS),
            "h1_binary": classification_metrics(y_gold_bin, y_h1_bin, BINARY_LABELS),  # type: ignore[arg-type]
            "h2_binary": classification_metrics(y_gold_bin, y_h2_bin, BINARY_LABELS),  # type: ignore[arg-type]
        }
        report["paired_h1_h2_meta"] = paired_conditions(h1, h2, "H1", "H2")

    out_json = args.out_json or (S / f"results/metrics/wice_binary_eval_{args.tag}.json")
    out_csv = args.out_csv or (S / f"results/metrics/wice_binary_eval_{args.tag}.csv")
    write_json(out_json, report)
    write_csv(out_csv, comparison_csv_rows(condition_results))
    print(json.dumps({k: v for k, v in report.items() if k != "conditions"}, indent=2))
    print("conditions:", list(condition_results.keys()))
    for cond, block in condition_results.items():
        cov = block["coverage"]
        bc = block["binary_classification"]
        print(
            f"  {cond}: evaluated {cov['valid']}/{cov['total_parents']} "
            f"(excluded missing pred: {cov['excluded_missing_prediction']}) "
            f"3-class acc={block['three_class']['accuracy']} f1={block['three_class']['f1']} "
            f"binary acc={bc['accuracy']} precision={bc['precision']} "
            f"recall={bc['recall']} f1={bc['f1']} macro_f1={bc['macro_f1']}"
        )
    print("Wrote", out_json)
    print("Wrote", out_csv)


if __name__ == "__main__":
    main()