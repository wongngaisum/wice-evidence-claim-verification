#!/usr/bin/env python3
"""P1–P4 direct parent verification (shared top-5 evidence)."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import digest, read_jsonl, write_json
from openrouter_client import OpenRouterClient
from parent_verify import verify_parent_cached
from prompt_builder import parent_prompt
from run_scope import experiment_suffix, load_parent_ids

CFG = json.loads((S / "configs/parent_run_config.json").read_text())
SCHEMA = json.loads((S / CFG["schema"]).read_text())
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


def few_shot_for(condition: str) -> list[dict] | None:
    if condition not in CFG.get("few_shot_conditions", []):
        return None
    data = json.loads((S / CFG["few_shot_path"]).read_text())
    return data.get("parent_examples")


def run(condition: str, model: str, full_dev: bool) -> None:
    suffix = experiment_suffix(full_dev)
    experiment_id = f"{condition}_openrouter_{suffix}"
    parents = {r["parent_id"]: r for r in read_jsonl(S / "data/parents_dev.jsonl")}
    items = load_parent_ids(full_dev)
    demos = few_shot_for(condition)
    path = Path(str(CANONICAL).format(condition=condition, suffix=suffix))
    canonical = load_canonical(path)
    client = OpenRouterClient(model)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    run_hash = digest({"condition": condition, "model": model, "cfg": CFG, "suffix": suffix})
    for pid in items:
        row = parents[pid]
        ids = list(row["evidence_ids"])
        evidence = [(i, row["evidence"][i]) for i in ids]
        prompt = parent_prompt(condition, row["claim"], evidence, demos=demos, meta=row.get("meta"))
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
            "condition": condition,
            "model": model,
            "cache_key_hash": entry.get("cache_key_hash"),
            "reused_from_cache": bool(entry.get("reused_from_cache")),
            "raw_response": entry.get("raw_response"),
        }
        write_canonical(path, canonical)
        print(pid, entry.get("prediction"), "gold", row["gold_label"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=CFG["conditions"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--full-dev", action="store_true")
    args = p.parse_args()
    run(args.condition, args.model, args.full_dev)


if __name__ == "__main__":
    main()