#!/usr/bin/env python3
"""Scan results/raw/*_canonical.jsonl and update docs/experiment_status.json."""

import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S.parents[1]))
from src.common import read_jsonl, write_json

RAW = S / "results/raw"
STATUS = S / "docs/experiment_status.json"
PROTO = json.loads((S / "configs/protocol.json").read_text())


def canonical_status(path: Path) -> dict:
    rows = read_jsonl(path)
    if not rows:
        return {"status": "empty", "n_parents": 0}
    with_pred = sum(1 for r in rows if r.get("parent_prediction"))
    expected = 349 if "dev349" in path.name else (25 if "pilot_v25" in path.name else None)
    complete = expected is not None and len(rows) >= expected and with_pred >= expected
    return {
        "status": "complete" if complete else "partial",
        "n_parents": len(rows),
        "n_with_prediction": with_pred,
        "expected_parents": expected,
        "path": str(path.relative_to(S)),
    }


def main():
    runs = {}
    for path in sorted(RAW.glob("*_canonical.jsonl")):
        key = path.stem.replace("_canonical", "")
        runs[key] = canonical_status(path)

    report = {
        "updated_from": "results/raw/*_canonical.jsonl",
        "protocol_version": PROTO.get("version"),
        "runs": runs,
        "not_executed_conditions": {
            k: v.get("status")
            for k, v in PROTO.get("experiments", {}).items()
            if isinstance(v, dict) and v.get("status") == "not_executed"
        },
    }
    write_json(STATUS, report)
    print(json.dumps(report, indent=2))
    print("Wrote", STATUS)


if __name__ == "__main__":
    main()