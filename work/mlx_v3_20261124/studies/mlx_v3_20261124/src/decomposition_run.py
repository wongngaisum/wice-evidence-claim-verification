"""Fetch or reuse cached LLM decomposition."""

from __future__ import annotations

from decomposition_cache import (
    decomposition_cache_key,
    decomposition_succeeded,
    load_decomposition,
    save_decomposition,
)
from openrouter_client import (
    OpenRouterClient,
    is_transient_truncation_failure,
    response_snapshot,
)
from prompt_builder import decomposition_prompt
from structured_validate import validate_against_schema

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.verification import can_aggregate_safely


def decomposition_mode_from_ctx(context_aware: bool) -> str:
    return "C2_context" if context_aware else "C1_claim_only"


def fetch_decomposition_cached(
    *,
    client: OpenRouterClient,
    experiment_id: str,
    context_aware: bool,
    model: str,
    parent_id: str,
    claim: str,
    meta: dict | None,
    schema: dict,
    cache_dir,
) -> dict:
    mode = decomposition_mode_from_ctx(context_aware)
    key_hash = decomposition_cache_key(experiment_id, mode, model, parent_id)
    entry = load_decomposition(cache_dir, key_hash) or {
        "cache_key": {
            "experiment_id": experiment_id,
            "decomposition_mode": mode,
            "model": model,
            "parent_id": parent_id,
        },
        "cache_key_hash": key_hash,
        "parsed": None,
        "success": False,
    }
    if decomposition_succeeded(entry):
        entry["reused_from_cache"] = True
        return entry

    import sys

    print(f"  decomposition API {parent_id} …", flush=True, file=sys.stderr)
    prompt = decomposition_prompt(claim, meta, context_aware=context_aware)
    dc = client.generation.get("decomposition_deepseek") or {}
    max_tok = int(
        dc.get("initial_max_tokens")
        or client.generation.get("max_output_tokens_decomposition", 16384)
    )
    retry_cap = int(dc.get("truncation_retry_max_tokens", 32768))
    messages = [{"role": "user", "content": prompt}]
    resp = client.chat_json(messages, schema, schema_name="decomposition", max_tokens=max_tok)
    if resp.get("parsed") is None and is_transient_truncation_failure(resp):
        resp = client.chat_json(messages, schema, schema_name="decomposition", max_tokens=retry_cap)
    parsed = resp.get("parsed")
    schema_errors = validate_against_schema(parsed, schema) if parsed else ["no parse"]
    subs = (parsed or {}).get("subclaims") or []
    safe = can_aggregate_safely(claim, subs) if subs else False
    entry["success"] = not schema_errors and bool(subs)
    entry["parsed"] = parsed
    entry["aggregate_safe"] = safe
    entry["schema_errors"] = schema_errors
    entry["raw_response"] = response_snapshot(resp)
    if not safe and subs:
        entry["aggregate_unsafe_reason"] = "can_aggregate_safely returned False"
    save_decomposition(cache_dir, key_hash, entry)
    return entry


def subclaims_to_units(parent_id: str, subclaims: list[dict]) -> list[dict]:
    units = []
    for i, sc in enumerate(subclaims):
        units.append(
            {
                "child_id": f"{parent_id}-gen-{i}",
                "text": sc["text"],
                "source_span": sc.get("source_span"),
                "logical_relation": sc.get("logical_relation"),
            }
        )
    return units