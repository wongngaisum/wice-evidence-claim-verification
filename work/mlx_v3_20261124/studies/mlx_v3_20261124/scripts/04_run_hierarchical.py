#!/usr/bin/env python3
"""H1–H5 hierarchical verification with child cache and canonical parent records."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import append, digest, read_jsonl, write_json
from src.retrieval import Retriever
from hierarchical_assemble import build_child_row_from_cache, reassemble_parent
from hierarchical_child_verify import verify_child_cached
from openrouter_client import OpenRouterClient
from prompt_builder import child_prompt
from verifier_input import assert_no_gold_in_prompt, child_query_text, child_verification_unit
from evidence_modes import h3_child_evidence_ids
from decomposition_run import fetch_decomposition_cached, subclaims_to_units
from run_scope import load_parent_ids

SCHEMA_CHILD = json.loads((S / "configs/schemas/child_verdict.json").read_text())
SCHEMA_DECOMP = json.loads((S / "configs/schemas/decomposition.json").read_text())
RUN_CFG = json.loads((S / "configs/hierarchical_run_config.json").read_text())
DECOMP_CACHE = S / "results/cache/decomposition"

LEGACY_PARENT_RAW = S / "results/raw/{condition}_openrouter_{suffix}.jsonl"
CANONICAL_PARENT_RAW = S / "results/raw/{condition}_openrouter_{suffix}_canonical.jsonl"
PARENT_ATTEMPTS_RAW = S / "results/raw/{condition}_openrouter_{suffix}_parent_attempts.jsonl"
CHILD_CACHE_DIR = S / "results/cache/hierarchical_children"


def child_evidence_ids(
    condition: str,
    parent_row: dict,
    unit: dict,
    retriever: Retriever | None,
    child_gold: dict | None,
) -> list[int]:
    k = RUN_CFG["retrieval_k"]
    if condition == "H1":
        return list(parent_row["evidence_ids"])
    if condition == "H2":
        assert retriever is not None
        ranking = retriever.rank(child_query_text(unit), parent_row["evidence"])["hybrid"]
        return ranking[:k]
    if condition == "H3":
        assert child_gold is not None
        return h3_child_evidence_ids(child_gold, parent_row, k=k)
    if condition in ("H4", "H5"):
        assert retriever is not None
        ranking = retriever.rank(child_query_text(unit), parent_row["evidence"])["hybrid"]
        return ranking[:k]
    raise ValueError(f"unsupported condition {condition}")


def children_for_parent(
    condition: str,
    pid: str,
    parent_row: dict,
    gold: dict,
    client: OpenRouterClient,
    experiment_id: str,
    model: str,
) -> tuple[list[dict], str | None]:
    """Return (child specs with gold_label_eval_only optional, skip_reason)."""
    cond = RUN_CFG["conditions"][condition]
    decomp = cond.get("decomposition", "gold_children")
    if decomp == "gold_children":
        return gold[pid], None
    ctx = bool(cond.get("decomposition_context_aware"))
    DECOMP_CACHE.mkdir(parents=True, exist_ok=True)
    entry = fetch_decomposition_cached(
        client=client,
        experiment_id=experiment_id,
        context_aware=ctx,
        model=model,
        parent_id=pid,
        claim=parent_row["claim"],
        meta=parent_row.get("meta"),
        schema=SCHEMA_DECOMP,
        cache_dir=DECOMP_CACHE,
    )
    if not entry.get("success"):
        return [], "decomposition_failed"
    if not entry.get("aggregate_safe"):
        return [], "decomposition_not_aggregate_safe"
    units = subclaims_to_units(pid, entry["parsed"]["subclaims"])
    children = [
        {**u, "gold_label": None, "gold_label_eval_only": None, "generated": True}
        for u in units
    ]
    return children, None


def load_canonical_parents(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["parent_id"]: r for r in read_jsonl(path)}


def write_canonical_parents(path: Path, records: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for pid in sorted(records):
            f.write(json.dumps(records[pid], ensure_ascii=False) + "\n")


def run(
    condition: str,
    model: str,
    use_pilot_manifest: bool = True,
    parent_ids: list[str] | None = None,
):
    experiment_id = (
        f"{condition}_openrouter_pilot_v25"
        if use_pilot_manifest
        else f"{condition}_openrouter_dev349"
    )
    canonical_suffix = "pilot_v25" if use_pilot_manifest else "dev349"
    parents = {r["parent_id"]: r for r in read_jsonl(S / "data/parents_dev.jsonl")}
    gold = json.loads((S / "data/gold_children_dev.json").read_text())
    retriever = Retriever() if condition in ("H2", "H4", "H5") else None
    items = parent_ids or load_parent_ids(full_dev=not use_pilot_manifest)
    fmt = {"condition": condition, "suffix": canonical_suffix}
    canonical_path = Path(str(CANONICAL_PARENT_RAW).format(**fmt))
    attempts_path = Path(str(PARENT_ATTEMPTS_RAW).format(**fmt))
    canonical = load_canonical_parents(canonical_path)
    CHILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenRouterClient(model)
    run_hash = digest(
        {
            "condition": condition,
            "model": model,
            "parent_ids": items,
            "run_config": RUN_CFG,
            "schema": SCHEMA_CHILD,
            "recovery": "child_cache_v1",
        }
    )
    summary_calls = 0
    summary_in = 0
    summary_out = 0
    new_api_calls = 0
    cache_hits = 0
    for pid in items:
        parent_row = parents[pid]
        child_specs, decomp_skip = children_for_parent(
            condition, pid, parent_row, gold, client, experiment_id, model
        )
        child_rows = []
        if decomp_skip:
            record = {
                "experiment_id": experiment_id,
                "run_hash": run_hash,
                "parent_id": pid,
                "gold_label_eval_only": parent_row["gold_label"],
                "parent_prediction": None,
                "aggregation_skipped_reason": decomp_skip,
                "child_count": 0,
                "children": [],
                "model": model,
                "condition_evidence": RUN_CFG["conditions"][condition]["evidence_mode"],
            }
            append(attempts_path, {**record, "attempt_type": "decomposition_skip"})
            canonical[pid] = record
            write_canonical_parents(canonical_path, canonical)
            print(pid, None, "gold", parent_row["gold_label"], f"skip={decomp_skip}")
            continue
        for child in child_specs:
            unit = child_verification_unit(child)
            ids = child_evidence_ids(
                condition, parent_row, unit, retriever, child_gold=child
            )
            evidence = [(i, parent_row["evidence"][i]) for i in ids]
            prompt = child_prompt(unit["text"], evidence)
            assert_no_gold_in_prompt(prompt, unit)
            gold_eval = child.get("gold_label_eval_only") or child.get("gold_label")
            cache_entry = verify_child_cached(
                client=client,
                experiment_id=experiment_id,
                condition=condition,
                model=model,
                parent_id=pid,
                unit=unit,
                evidence=evidence,
                prompt=prompt,
                schema=SCHEMA_CHILD,
                cache_dir=CHILD_CACHE_DIR,
                gold_label_eval_only=gold_eval,
                evidence_ids=ids,
            )
            if cache_entry.get("reused_from_cache"):
                cache_hits += 1
            else:
                new_api_calls += cache_entry.get("attempt_count", 1)
            for att in cache_entry.get("attempts") or []:
                summary_calls += 1
                u = (att.get("usage") or att.get("raw_response", {}).get("usage")) or {}
                summary_in += int(u.get("prompt_tokens") or 0)
                summary_out += int(u.get("completion_tokens") or 0)
            child_rows.append(
                build_child_row_from_cache(
                    cache_entry,
                    {
                        "child_id": unit["child_id"],
                        "text": unit["text"],
                        "evidence_ids_presented": ids,
                        "gold_label_eval_only": gold_eval,
                        "reused_from_cache": bool(cache_entry.get("reused_from_cache")),
                    },
                )
            )
        parent_pred, skip_reason = reassemble_parent(child_rows)
        record = {
            "experiment_id": experiment_id,
            "run_hash": run_hash,
            "parent_id": pid,
            "gold_label_eval_only": parent_row["gold_label"],
            "parent_prediction": parent_pred,
            "aggregation": "wice_deterministic",
            "aggregation_skipped_reason": skip_reason,
            "aggregation_note": "model child labels only",
            "child_count": len(child_rows),
            "children": child_rows,
            "model": model,
            "condition_evidence": RUN_CFG["conditions"][condition]["evidence_mode"],
        }
        append(attempts_path, {**record, "attempt_type": "canonical_reassemble"})
        canonical[pid] = record
        write_canonical_parents(canonical_path, canonical)
        print(
            pid,
            parent_pred,
            "gold",
            parent_row["gold_label"],
            f"n_children={len(child_rows)}",
            f"skip={skip_reason}",
        )
    write_json(
        S / f"results/metrics/{condition}_{canonical_suffix}_overhead.json",
        {
            "parent_count": len(items),
            "cache_hits": cache_hits,
            "new_api_call_phases": new_api_calls,
            "logged_call_records": summary_calls,
            "input_tokens": summary_in,
            "output_tokens": summary_out,
            "run_hash": run_hash,
            "canonical_path": str(canonical_path),
            "legacy_raw_preserved": str(LEGACY_PARENT_RAW).format(**fmt),
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=["H1", "H2", "H3", "H4", "H5"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--full-dev", action="store_true")
    args = p.parse_args()
    run(args.condition, args.model, use_pilot_manifest=not args.full_dev)


if __name__ == "__main__":
    main()