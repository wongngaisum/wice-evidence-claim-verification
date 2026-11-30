"""Strip evaluation-only gold fields before any model call."""

from __future__ import annotations

FORBIDDEN_PROMPT_MARKERS = (
    '"gold_label"',
    '"supporting_sentences"',
    "GOLD_LABEL:",
    "SUPPORTING_SENTENCES:",
)


def child_verification_unit(child: dict) -> dict:
    """Verifier-safe child unit: text + stable id only."""
    return {
        "child_id": child["child_id"],
        "text": child["text"],
    }


def child_query_text(child: dict) -> str:
    """Retrieval query text — subclaim surface form only (no gold annotations)."""
    return child["text"]


def assert_no_gold_in_prompt(prompt: str, unit: dict) -> None:
    """Fail fast if evaluation field names or gold annotation blobs were embedded in the prompt.

    WiCE label *names* (supported / partially_supported / not_supported) appear in the
    instruction block by design — we do not substring-match those against gold_label.
    """
    if unit["text"] not in prompt:
        raise ValueError("subclaim text missing from verifier prompt")
    for marker in FORBIDDEN_PROMPT_MARKERS:
        if marker in prompt:
            raise ValueError(f"evaluation marker leaked into verifier prompt: {marker}")