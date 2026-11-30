#!/usr/bin/env python3
"""Ctx C1/C2: run decomposition only (cache for H5 / analysis)."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from openrouter_client import OpenRouterClient
from decomposition_run import fetch_decomposition_cached
from run_scope import experiment_suffix, load_parent_ids
from src.common import read_jsonl, write_json

SCHEMA = json.loads((S / "configs/schemas/decomposition.json").read_text())
CACHE_DIR = S / "results/cache/decomposition"
METRICS = S / "results/metrics"


def run(condition: str, model: str, full_dev: bool) -> None:
    assert condition in ("C1", "C2")
    suffix = experiment_suffix(full_dev)
    experiment_id = f"{condition}_openrouter_{suffix}"
    context_aware = condition == "C2"
    parents = {r["parent_id"]: r for r in read_jsonl(S / "data/parents_dev.jsonl")}
    items = load_parent_ids(full_dev)
    client = OpenRouterClient(model)
    summary = {
        "experiment_id": experiment_id,
        "condition": condition,
        "n_parents": len(items),
        "success": 0,
        "aggregate_safe": 0,
        "cache_hits": 0,
    }
    for i, pid in enumerate(items, 1):
        row = parents[pid]
        print(f"[{i}/{len(items)}] {pid} …", flush=True)
        entry = fetch_decomposition_cached(
            client=client,
            experiment_id=experiment_id,
            context_aware=context_aware,
            model=model,
            parent_id=pid,
            claim=row["claim"],
            meta=row.get("meta"),
            schema=SCHEMA,
            cache_dir=CACHE_DIR,
        )
        if entry.get("reused_from_cache"):
            summary["cache_hits"] += 1
        if entry.get("success"):
            summary["success"] += 1
        if entry.get("aggregate_safe"):
            summary["aggregate_safe"] += 1
        n_sub = len((entry.get("parsed") or {}).get("subclaims") or [])
        tag = "cache" if entry.get("reused_from_cache") else "api"
        print(pid, "subclaims", n_sub, "safe", entry.get("aggregate_safe"), tag, flush=True)
    out = METRICS / f"{condition}_{suffix}_decomposition.json"
    write_json(out, summary)
    print("Wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=["C1", "C2"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--full-dev", action="store_true")
    args = p.parse_args()
    run(args.condition, args.model, args.full_dev)


if __name__ == "__main__":
    main()