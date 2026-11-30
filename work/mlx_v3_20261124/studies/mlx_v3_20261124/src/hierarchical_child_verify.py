"""Child verification with cache, truncation retry, and validation."""

from __future__ import annotations

from hierarchical_cache import (
    append_child_attempt,
    child_cache_key,
    child_succeeded,
    load_child_cache,
    save_child_cache,
)
from openrouter_client import OpenRouterClient, response_snapshot
from structured_validate import validate_child_response


def verify_child_cached(
    *,
    client: OpenRouterClient,
    experiment_id: str,
    condition: str,
    model: str,
    parent_id: str,
    unit: dict,
    evidence: list[tuple[int, str]],
    prompt: str,
    schema: dict,
    cache_dir,
    gold_label_eval_only: str,
    evidence_ids: list[int],
) -> dict:
    key_hash = child_cache_key(experiment_id, condition, model, parent_id, unit["child_id"])
    entry = load_child_cache(cache_dir, key_hash) or {
        "cache_key": {
            "experiment_id": experiment_id,
            "condition": condition,
            "model": model,
            "parent_id": parent_id,
            "child_id": unit["child_id"],
        },
        "cache_key_hash": key_hash,
        "prediction": None,
        "success": False,
        "attempts": [],
        "failure_reasons": [],
    }
    if child_succeeded(entry):
        entry["reused_from_cache"] = True
        return entry

    allowed = {i for i, _ in evidence}
    resp = client.chat_json_hierarchical(prompt, schema, schema_name="child_verdict")
    validation = validate_child_response(resp.get("parsed"), schema, allowed)
    resp["validation_status"] = validation
    for phase in resp.get("hierarchical_call_log") or [
        {"phase": "single", "response": response_snapshot(resp)}
    ]:
        snap = response_snapshot(phase.get("response")) or phase.get("response") or {}
        entry = append_child_attempt(
            entry,
            {
                "phase": phase.get("phase"),
                "request_max_tokens": snap.get("request_max_tokens"),
                "reasoning_effort": snap.get("reasoning_effort"),
                "finish_reason": snap.get("finish_reason"),
                "usage": snap.get("usage"),
                "provider": snap.get("provider"),
                "validation_error": snap.get("validation_error"),
                "raw_response": snap,
            },
        )

    label = resp.get("parsed", {}).get("label") if resp.get("parsed") else None
    if validation.get("semantic_ok") and label:
        entry["success"] = True
        entry["prediction"] = label
        entry["final_response"] = response_snapshot(resp)
        entry["failure_reasons"] = []
    else:
        entry["success"] = False
        entry["prediction"] = None
        entry["final_response"] = response_snapshot(resp)
        reason = resp.get("validation_error") or validation.get("errors") or ["unknown"]
        if isinstance(reason, list):
            reason = "; ".join(reason)
        entry.setdefault("failure_reasons", []).append(str(reason))

    save_child_cache(cache_dir, key_hash, entry)
    return entry