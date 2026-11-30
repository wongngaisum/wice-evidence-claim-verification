"""Cached parent verifier (P*, L*)."""

from __future__ import annotations

from parent_verify_cache import (
    load_cache,
    parent_cache_key,
    parent_succeeded,
    save_cache,
)
from openrouter_client import OpenRouterClient
from structured_validate import validate_child_response


def verify_parent_cached(
    *,
    client: OpenRouterClient,
    experiment_id: str,
    condition: str,
    model: str,
    parent_id: str,
    prompt: str,
    schema: dict,
    cache_dir,
    evidence_ids: list[int],
) -> dict:
    key_hash = parent_cache_key(experiment_id, condition, model, parent_id)
    entry = load_cache(cache_dir, key_hash) or {
        "cache_key": {
            "experiment_id": experiment_id,
            "condition": condition,
            "model": model,
            "parent_id": parent_id,
        },
        "cache_key_hash": key_hash,
        "prediction": None,
        "success": False,
    }
    if parent_succeeded(entry):
        entry["reused_from_cache"] = True
        return entry

    resp = client.chat_json_parent(prompt, schema, schema_name="parent_verdict")
    allowed = set(evidence_ids)
    validation = validate_child_response(resp.get("parsed"), schema, allowed)
    label = (resp.get("parsed") or {}).get("label")
    entry["validation"] = validation
    entry["raw_response"] = {
        k: v
        for k, v in resp.items()
        if k not in ("parent_call_log",)
    }
    entry["parent_call_log"] = resp.get("parent_call_log") or []
    entry["attempt_count"] = resp.get("attempt_count", 1)
    entry["evidence_ids_presented"] = evidence_ids
    if validation.get("semantic_ok") and label:
        entry["success"] = True
        entry["prediction"] = label
    else:
        entry["success"] = False
        entry["prediction"] = None
    save_cache(cache_dir, key_hash, entry)
    return entry