#!/usr/bin/env python3
import sys, argparse, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import ROOT, load, append, write_json, read_jsonl, sample
from src.retrieval import Retriever, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    p.add_argument("--subset", default="claim", choices=["claim", "subclaim"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--queries", default="original,raw")
    a = p.parse_args()
    if a.split == "test" and not (ROOT / "configs/frozen_stage2.json").exists():
        raise SystemExit("Test inference requires a frozen Stage 2 protocol")
    rows = sample(load(a.subset, a.split), a.limit)
    parents = {r["meta"]["id"]: r for r in load("claim", a.split)}
    out = ROOT / f"results/raw/retrieval_{a.subset}_{a.split}.jsonl"
    done = {(r["example_id"], r["query_strategy"]) for r in read_jsonl(out)}
    retriever = Retriever()
    for old in read_jsonl(out):
        if old.get("config_hash") and old["config_hash"] != retriever.config_hash:
            raise ValueError(
                "Existing retrieval uses a different config; preserve it and use a distinct run output"
            )
        if not old.get("config_hash") and retriever.settings != {
            "k": 5,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "rrf_constant": 60,
        }:
            raise ValueError(
                "Legacy retrieval is valid only for the recorded original defaults"
            )
    for j, row in enumerate(rows):
        parent = (
            parents[row["meta"]["id"].rsplit("-", 1)[0]]
            if a.subset == "subclaim"
            else row
        )
        for strategy in a.queries.split(","):
            if a.subset == "claim" and strategy != "original":
                continue
            if (row["meta"]["id"], strategy) in done:
                continue
            query = (
                parent["claim"]
                if strategy == "original"
                else (
                    row["claim"] + " Original claim context: " + parent["claim"]
                    if strategy == "context"
                    else row["claim"]
                )
            )
            start = time.perf_counter()
            ranks = retriever.rank(query, row["evidence"])
            append(
                out,
                {
                    "config_hash": retriever.config_hash,
                    "retrieval_settings": retriever.settings,
                    "example_id": row["meta"]["id"],
                    "subset": a.subset,
                    "split": a.split,
                    "query_strategy": strategy,
                    "query": query,
                    "rankings": ranks,
                    "metrics": {m: metrics(rank, row) for m, rank in ranks.items()},
                    "seconds": time.perf_counter() - start,
                },
            )
        if j % 25 == 0:
            print(f"{a.subset}/{a.split} {j + 1}/{len(rows)}", flush=True)
    result = {}
    records = read_jsonl(out)
    allowed = {r["meta"]["id"] for r in rows}
    for strategy in sorted({r["query_strategy"] for r in records}):
        for method in ["bm25", "dense", "hybrid"]:
            ms = [
                r["metrics"][method]
                for r in records
                if r["example_id"] in allowed
                and r["query_strategy"] == strategy
                and r["metrics"][method] is not None
            ]
            result[f"{strategy}/{method}"] = (
                {"n": len(ms), **{k: float(np.mean([m[k] for m in ms])) for k in ms[0]}}
                if ms
                else {"n": 0}
            )
    write_json(ROOT / f"results/metrics/retrieval_{a.subset}_{a.split}.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
