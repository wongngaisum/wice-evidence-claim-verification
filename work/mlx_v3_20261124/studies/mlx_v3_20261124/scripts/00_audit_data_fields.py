#!/usr/bin/env python3
"""Audit WiCE JSONL fields and compare with v2 common tables."""

import json
import sys
from collections import Counter
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import load, write_json


def parent_id_from_subclaim(meta_id: str) -> str:
    if "-" in meta_id:
        return meta_id.rsplit("-", 1)[0]
    return meta_id


def audit_raw(split: str = "dev") -> dict:
    parents = load("claim", split)
    children = load("subclaim", split)
    meta_keys = Counter()
    ctx_nonempty = 0
    for row in parents:
        meta = row.get("meta") or {}
        meta_keys.update(meta.keys())
        if (meta.get("claim_context") or "").strip():
            ctx_nonempty += 1
    grouped: dict[str, int] = Counter()
    for row in children:
        pid = parent_id_from_subclaim(row["meta"]["id"])
        grouped[pid] += 1
    return {
        "split": split,
        "parent_count": len(parents),
        "subclaim_count": len(children),
        "parent_meta_keys": sorted(meta_keys),
        "parents_with_nonempty_claim_context": ctx_nonempty,
        "gold_children_per_parent": {
            "min": min(grouped.values()) if grouped else 0,
            "max": max(grouped.values()) if grouped else 0,
            "mean": round(sum(grouped.values()) / len(grouped), 2) if grouped else 0,
        },
    }


def main():
    report = {
        "raw_claim_fields": audit_raw("dev"),
        "train_subclaims_for_few_shot": audit_raw("train"),
        "v2_common_dev_present": (S / "data/common_dev.jsonl").exists(),
        "notes": [
            "v2 common_dev.jsonl omits meta.claim_title/section/context",
            "v3 does not overwrite v2 results under docs/v2_lineage.txt",
        ],
    }
    out = S / "docs/data_field_audit.json"
    write_json(out, report)
    print(json.dumps(report, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()