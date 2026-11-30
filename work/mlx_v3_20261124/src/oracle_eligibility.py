"""H3/L5: positive-support oracle applies only where annotations exist."""

from __future__ import annotations

from .common import gold_sets


def has_positive_support_annotation(row: dict) -> bool:
    """True iff at least one non-empty alternative support set exists."""
    return bool(gold_sets(row))


def oracle_evidence_eligible(row: dict) -> bool:
    """Eligible for positive-only oracle retrieval (H3 child or L5).

    Not Supported rows and empty support annotations are ineligible.
    Do not treat oracle metrics as a full three-class upper bound.
    """
    if row.get("label") == "not_supported" or row.get("gold_label") == "not_supported":
        return False
    return has_positive_support_annotation(row)


def ineligible_reason(row: dict) -> str | None:
    if row.get("label") == "not_supported" or row.get("gold_label") == "not_supported":
        return "not_supported_no_positive_oracle"
    if not has_positive_support_annotation(row):
        return "empty_support_annotations"
    return None