#!/usr/bin/env python3
"""D2-H: LLM decomposition (claim-only) + per-child retrieval + WiCE aggregation."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import append, digest, read_jsonl
from src.retrieval import Retriever

# Import shared hierarchical helpers from 04_run_hierarchical (same study).
import importlib.util

_hier = Path(__file__).with_name("04_run_hierarchical.py")
_spec = importlib.util.spec_from_file_location("hier_mod", _hier)
hier = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hier)

from openrouter_client import OpenRouterClient
from prompt_builder import child_prompt
from run_scope import experiment_suffix, load_parent_ids
from verifier_input import assert_no_gold_in_prompt, child_verification_unit

CONDITION = "D2H"
SCHEMA_CHILD = json.loads((S / "configs/schemas/child_verdict.json").read_text())
CANONICAL = S / "results/raw/{condition}_openrouter_{suffix}_canonical.jsonl"
ATTEMPTS = S / "results/raw/{condition}_openrouter_{suffix}_parent_attempts.jsonl"


def run(model: str, full_dev: bool) -> None:
    suffix = experiment_suffix(full_dev)
    experiment_id = f"{CONDITION}_openrouter_{suffix}"
    fmt = {"condition": CONDITION, "suffix": suffix}
    parents = {r["parent_id"]: r for r in read_jsonl(S / "data/parents_dev.jsonl")}
    gold = json.loads((S / "data/gold_children_dev.json").read_text())
    items = load_parent_ids(full_dev)
    canonical_path = Path(str(CANONICAL).format(**fmt))
    attempts_path = Path(str(ATTEMPTS).format(**fmt))
    canonical = hier.load_canonical_parents(canonical_path)
    client = OpenRouterClient(model)
    retriever = Retriever()
    run_hash = digest({"condition": CONDITION, "model": model, "suffix": suffix})
    for pid in items:
        parent_row = parents[pid]
        child_specs, decomp_skip = hier.children_for_parent(
            "H4", pid, parent_row, gold, client, experiment_id, model
        )
        if decomp_skip:
            print(pid, "skip", decomp_skip)
            continue
        child_rows = []
        for child in child_specs:
            unit = child_verification_unit(child)
            ids = hier.child_evidence_ids(
                "H4", parent_row, unit, retriever, child_gold=child
            )
            evidence = [(i, parent_row["evidence"][i]) for i in ids]
            prompt = child_prompt(unit["text"], evidence)
            assert_no_gold_in_prompt(prompt, unit)
            cache_entry = hier.verify_child_cached(
                client=client,
                experiment_id=experiment_id,
                condition=CONDITION,
                model=model,
                parent_id=pid,
                unit=unit,
                evidence=evidence,
                prompt=prompt,
                schema=SCHEMA_CHILD,
                cache_dir=hier.CHILD_CACHE_DIR,
                gold_label_eval_only=None,
                evidence_ids=ids,
            )
            child_rows.append(
                hier.build_child_row_from_cache(
                    cache_entry,
                    {
                        "child_id": unit["child_id"],
                        "text": unit["text"],
                        "evidence_ids_presented": ids,
                        "gold_label_eval_only": None,
                    },
                )
            )
        parent_pred, skip_reason = hier.reassemble_parent(child_rows)
        record = {
            "experiment_id": experiment_id,
            "run_hash": run_hash,
            "parent_id": pid,
            "gold_label_eval_only": parent_row["gold_label"],
            "parent_prediction": parent_pred,
            "aggregation_skipped_reason": skip_reason,
            "children": child_rows,
            "child_count": len(child_rows),
            "model": model,
            "condition_evidence": "d2h_llm_decomposition_child_top5",
        }
        append(attempts_path, record)
        canonical[pid] = record
        hier.write_canonical_parents(canonical_path, canonical)
        print(pid, parent_pred, "gold", parent_row["gold_label"], f"skip={skip_reason}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--full-dev", action="store_true")
    args = p.parse_args()
    run(args.model, args.full_dev)


if __name__ == "__main__":
    main()