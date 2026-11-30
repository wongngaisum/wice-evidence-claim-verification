#!/usr/bin/env python3
"""L1–L5 parent direct verification with different evidence access modes (P1 prompt)."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import digest, read_jsonl, write_json
from src.retrieval import Retriever
from evidence_modes import l_condition_evidence_ids
from openrouter_client import OpenRouterClient
from parent_verify import verify_parent_cached
from prompt_builder import parent_prompt
from run_scope import experiment_suffix, load_parent_ids

PROTO = json.loads((S / "configs/protocol.json").read_text())
SCHEMA = json.loads((S / "configs/schemas/parent_verdict.json").read_text())
CACHE_DIR = S / "results/cache/parent_verify"
CANONICAL = S / "results/raw/{condition}_openrouter_{suffix}_canonical.jsonl"


def load_canonical(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["parent_id"]: r for r in read_jsonl(path)}


def write_canonical(path: Path, records: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for pid in sorted(records):
            f.write(json.dumps(records[pid], ensure_ascii=False) + "\n")


def run(condition: str, model: str, full_dev: bool) -> None:
    suffix = experiment_suffix(full_dev)
    experiment_id = f"{condition}_openrouter_{suffix}"
    parents = {r["parent_id"]: r for r in read_jsonl(S / "data/parents_dev.jsonl")}
    items = load_parent_ids(full_dev)
    path = Path(str(CANONICAL).format(condition=condition, suffix=suffix))
    canonical = load_canonical(path)
    client = OpenRouterClient(model)
    retriever = Retriever() if condition == "L4" else None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    run_hash = digest({"condition": condition, "model": model, "suffix": suffix})
    for pid in items:
        row = parents[pid]
        ids, meta = l_condition_evidence_ids(condition, row, retriever, PROTO)
        evidence = [(i, row["evidence"][i]) for i in ids]
        prompt = parent_prompt("P1", row["claim"], evidence, meta=row.get("meta"))
        entry = verify_parent_cached(
            client=client,
            experiment_id=experiment_id,
            condition=condition,
            model=model,
            parent_id=pid,
            prompt=prompt,
            schema=SCHEMA,
            cache_dir=CACHE_DIR,
            evidence_ids=ids,
        )
        canonical[pid] = {
            "experiment_id": experiment_id,
            "run_hash": run_hash,
            "parent_id": pid,
            "gold_label_eval_only": row["gold_label"],
            "parent_prediction": entry.get("prediction"),
            "evidence_ids_presented": ids,
            "evidence_access_meta": meta,
            "condition": condition,
            "model": model,
        }
        write_canonical(path, canonical)
        print(pid, entry.get("prediction"), "gold", row["gold_label"], meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=["L1", "L2", "L3", "L4", "L5"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--full-dev", action="store_true")
    args = p.parse_args()
    run(args.condition, args.model, args.full_dev)


if __name__ == "__main__":
    main()