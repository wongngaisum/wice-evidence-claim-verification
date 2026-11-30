#!/usr/bin/env python3
"""Classification metrics for any parent canonical JSONL."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import read_jsonl, write_json
from src.evaluation import classification

CANONICAL_GLOB_HELP = "e.g. results/raw/H1_openrouter_dev349_canonical.jsonl"


def canonical_to_rows(path: Path) -> list[dict]:
    rows = []
    for r in read_jsonl(path):
        pred = r.get("parent_prediction")
        rows.append(
            {
                "example_id": r["parent_id"],
                "gold_label": r["gold_label_eval_only"],
                "prediction": pred,
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--canonical", type=Path, required=True, help=CANONICAL_GLOB_HELP)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if not args.canonical.exists():
        raise SystemExit(f"Missing {args.canonical}")
    metrics = classification(canonical_to_rows(args.canonical))
    metrics["source"] = str(args.canonical)
    out = args.out or S / "results/metrics" / f"eval_{args.canonical.stem}.json"
    write_json(out, metrics)
    print(json.dumps(metrics, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()