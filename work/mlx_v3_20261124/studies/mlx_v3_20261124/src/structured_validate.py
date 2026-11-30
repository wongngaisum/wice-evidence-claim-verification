"""JSON schema + semantic validation for OpenRouter responses."""

from __future__ import annotations

import json

from openrouter_client import validate_citations


def validate_against_schema(parsed: dict, schema: dict) -> list[str]:
    import jsonschema

    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(parsed), key=lambda e: e.path)
    return [e.message for e in errors]


def validate_child_response(
    parsed: dict | None, schema: dict, allowed_evidence_ids: set[int]
) -> dict:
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
    if parsed.get("label") not in {
        "supported",
        "partially_supported",
        "not_supported",
    }:
        return {
            "json_ok": True,
            "schema_ok": True,
            "semantic_ok": False,
            "errors": ["invalid label enum"],
        }
    try:
        validate_citations(parsed, allowed_evidence_ids)
    except ValueError as exc:
        return {
            "json_ok": True,
            "schema_ok": True,
            "semantic_ok": False,
            "errors": [str(exc)],
        }
    return {"json_ok": True, "schema_ok": True, "semantic_ok": True, "errors": []}


def pilot_success(record: dict) -> bool:
    """Structured-output pilot passes only if JSON + schema + evidence membership all OK."""
    pr = record.get("parent_response", {})
    pv = record.get("parent_validation", {})
    if not pv.get("semantic_ok"):
        return False
    for c in record.get("child_results", []):
        if not c.get("validation", {}).get("semantic_ok"):
            return False
    return pr.get("parsed") is not None