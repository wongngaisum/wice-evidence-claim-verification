#!/usr/bin/env python3
"""Stratified pilot: OpenRouter strict JSON + schema + evidence-ID membership checks."""

import argparse
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S / "src"))
from openrouter_client import OpenRouterClient
from prompt_builder import child_prompt, parent_prompt
from structured_validate import validate_child_response, validate_against_schema
from verifier_input import child_verification_unit

SCHEMA_CHILD = json.loads((S / "configs/schemas/child_verdict.json").read_text())
SCHEMA_PARENT = json.loads((S / "configs/schemas/parent_verdict.json").read_text())


def parents_for_pilot(n: int) -> list[dict]:
    manifest_path = S / "data/pilot_parent_ids_v25.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Run 01_prepare_v3.py to build pilot_parent_ids_v25.json")
    manifest = json.loads(manifest_path.read_text())
    ids = manifest["parent_ids"][:n]
    by_id = {
        json.loads(line)["parent_id"]: json.loads(line)
        for line in (S / "data/parents_dev.jsonl").open()
    }
    return [by_id[i] for i in ids]


def validate_parent(parsed: dict | None, schema: dict, allowed: set[int]) -> dict:
    if parsed is None:
        return {
            "json_ok": False,
            "schema_ok": False,
            "semantic_ok": False,
            "errors": ["missing parsed object"],
        }
    schema_errors = validate_against_schema(parsed, schema)
    if schema_errors:
        return {
            "json_ok": True,
            "schema_ok": False,
            "semantic_ok": False,
            "errors": schema_errors,
        }
    cited = set(parsed.get("evidence_ids") or [])
    for item in parsed.get("audit") or []:
        cited.update(item.get("evidence_ids") or [])
    if cited and not cited <= allowed:
        return {
            "json_ok": True,
            "schema_ok": True,
            "semantic_ok": False,
            "errors": [f"cited evidence not in presented set: {cited - allowed}"],
        }
    return {"json_ok": True, "schema_ok": True, "semantic_ok": True, "errors": []}


def enrich_response(resp: dict, validation: dict) -> dict:
    resp = dict(resp)
    resp["structured_output"] = {
        "response_format": "json_schema",
        "strict": True,
        "require_parameters": True,
    }
    resp["validation_status"] = validation
    resp["request_enforcement"] = {
        "provider_require_parameters": True,
        "json_schema_strict": True,
    }
    return resp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3, help="First n ids from stratified pilot manifest")
    p.add_argument("--model", required=True)
    p.add_argument(
        "--output",
        default="results/raw/pilot_structured_output_stratified.jsonl",
        help="Append-only; does not delete prior pilot files",
    )
    args = p.parse_args()
    client = OpenRouterClient(args.model)
    rows = parents_for_pilot(args.n)
    log_path = S / args.output
    log_path.parent.mkdir(parents=True, exist_ok=True)
    gold = json.loads((S / "data/gold_children_dev.json").read_text())
    total_child_requests = 0
    for row in rows:
        evidence = [(i, row["evidence_texts"][str(i)]) for i in row["evidence_ids"]]
        allowed = {i for i, _ in evidence}
        parent_text = parent_prompt("P1", row["claim"], evidence)
        parent_resp = client.chat_json(
            [{"role": "user", "content": parent_text}],
            SCHEMA_PARENT,
            schema_name="parent_verdict",
        )
        parent_val = validate_parent(parent_resp.get("parsed"), SCHEMA_PARENT, allowed)
        parent_resp = enrich_response(parent_resp, parent_val)
        children = gold.get(row["parent_id"], [])[:1]
        child_results = []
        for ch in children:
            unit = child_verification_unit(ch)
            child_text = child_prompt(unit["text"], evidence)
            child_resp = client.chat_json(
                [{"role": "user", "content": child_text}],
                SCHEMA_CHILD,
                schema_name="child_verdict",
            )
            child_val = validate_child_response(child_resp.get("parsed"), SCHEMA_CHILD, allowed)
            child_resp = enrich_response(child_resp, child_val)
            total_child_requests += 1
            child_results.append(
                {
                    "child_id": unit["child_id"],
                    "gold_label_eval_only": ch["gold_label"],
                    "response": child_resp,
                    "validation": child_val,
                }
            )
        record = {
            "parent_id": row["parent_id"],
            "gold_label_eval_only": row["gold_label"],
            "parent_response": parent_resp,
            "parent_validation": parent_val,
            "child_results": child_results,
            "pilot_manifest": "data/pilot_parent_ids_v25.json",
        }
        with log_path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        child_ok = all(c["validation"]["semantic_ok"] for c in child_results)
        parent_ok = parent_val["semantic_ok"]
        ok = parent_ok and child_ok
        status = "PASS" if ok else "FAIL"
        detail = []
        if not parent_ok:
            detail.append(f"parent:{parent_resp.get('validation_error') or parent_val['errors']}")
        if not child_ok:
            detail.append("child:see validation")
        print(
            row["parent_id"],
            status,
            parent_resp.get("provider"),
            f"parent_ok={parent_ok} child_ok={child_ok}",
            "; ".join(detail) if detail else "",
        )
    print("Wrote (append)", log_path, "child_requests", total_child_requests)


if __name__ == "__main__":
    main()