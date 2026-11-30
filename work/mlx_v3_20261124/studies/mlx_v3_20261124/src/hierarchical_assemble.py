"""Reassemble parent records from cached child predictions."""

from __future__ import annotations

from src.wice_aggregate import wice_aggregate


def reassemble_parent(
    children: list[dict],
) -> tuple[str | None, str | None]:
    """Return (parent_prediction, aggregation_skipped_reason)."""
    preds = [c.get("prediction") for c in children]
    if not children:
        return None, "no_children"
    if any(p is None for p in preds):
        missing = [c["child_id"] for c in children if c.get("prediction") is None]
        return None, f"incomplete_child_predictions:{','.join(missing)}"
    try:
        return wice_aggregate([p for p in preds if p is not None]), None
    except ValueError as exc:
        return None, f"aggregation_error:{exc}"


def build_child_row_from_cache(cache_entry: dict, presentation: dict) -> dict:
    return {
        "child_id": presentation["child_id"],
        "text": presentation["text"],
        "evidence_ids_presented": presentation["evidence_ids_presented"],
        "prediction": cache_entry.get("prediction"),
        "gold_label_eval_only": presentation.get("gold_label_eval_only"),
        "cache_key_hash": cache_entry.get("cache_key_hash"),
        "attempt_count": cache_entry.get("attempt_count", 0),
        "final_finish_reason": (cache_entry.get("final_response") or {}).get("finish_reason"),
        "failure_reasons": cache_entry.get("failure_reasons", []),
        "raw_response": cache_entry.get("final_response"),
        "reused_from_cache": presentation.get("reused_from_cache", False),
    }