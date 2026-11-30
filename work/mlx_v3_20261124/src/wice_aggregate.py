"""WiCE deterministic parent aggregation from child verdicts."""

from __future__ import annotations

LABELS = ("supported", "partially_supported", "not_supported")

# Backward-compatible alias requested in research plan.
wice_aggregate = None  # set after function definition


def wice_parent_aggregate(child_labels: list[str]) -> str:
    """Map model-predicted child WiCE labels to one parent label.

    Gold labels must never be passed here — evaluation only.
    """
    if not child_labels:
        raise ValueError("child_labels must be non-empty")
    for label in child_labels:
        if label not in LABELS:
            raise ValueError(f"invalid child label: {label!r}")
    if all(x == "supported" for x in child_labels):
        return "supported"
    if all(x == "not_supported" for x in child_labels):
        return "not_supported"
    return "partially_supported"


wice_aggregate = wice_parent_aggregate

# Documented few-shot mapping table (for tests and prompts).
AGGREGATION_EXAMPLES = {
    ("supported", "supported"): "supported",
    ("not_supported", "not_supported"): "not_supported",
    ("supported", "not_supported"): "partially_supported",
    ("supported", "partially_supported"): "partially_supported",
    ("partially_supported", "partially_supported"): "partially_supported",
    ("supported", "supported", "not_supported"): "partially_supported",
}