"""WiCE v3 prompt assembly (parent P*, child H*, context Ctx)."""

from __future__ import annotations

import json
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
PROMPTS = STUDY / "prompts"

WICE_DEFINITIONS = """WiCE source-support labels (relative to supplied evidence only):
- supported: all factual content in the claim is established by the cited-source evidence shown.
- partially_supported: some but not all factual content is established.
- not_supported: the shown evidence fails to establish the claim. This does NOT mean the claim is false in the real world.

Distinguish absence of support in the retrieved subset from absence in the full cited source. Cite only integer evidence IDs from the input."""

AGGREGATION_RULES = """Parent aggregation from child labels (deterministic WiCE rule):
- all supported -> supported
- all not_supported -> not_supported
- any other mixture -> partially_supported
Examples: [S,S]->S; [NS,NS]->NS; [S,NS]->PS; [S,PS]->PS; [PS,PS]->PS; [S,S,NS]->PS."""


def _read(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8").strip()


def format_evidence(evidence: list[tuple[int, str]], max_chars: int | None = None) -> str:
    lines = []
    for i, text in evidence:
        snippet = text if max_chars is None else text[:max_chars]
        lines.append(f"[{i}] {snippet}")
    return "\n".join(lines)


def format_claim_block(
    claim: str,
    meta: dict | None = None,
    include_context: bool = False,
) -> str:
    parts = [f"CLAIM: {claim}"]
    if include_context and meta:
        title = meta.get("claim_title") or ""
        section = meta.get("claim_section") or ""
        context = meta.get("claim_context") or ""
        if title:
            parts.append(f"CLAIM_TITLE: {title}")
        if section:
            parts.append(f"CLAIM_SECTION: {section}")
        if context:
            parts.append(f"CLAIM_CONTEXT: {context}")
    return "\n".join(parts)


def parent_prompt(
    condition: str,
    claim: str,
    evidence: list[tuple[int, str]],
    demos: list[dict] | None = None,
    meta: dict | None = None,
    sentence_chars: int = 900,
) -> str:
    """P1–P4 parent-level prompts."""
    blocks = [WICE_DEFINITIONS, _read(f"P_base_{condition}.txt")]
    if demos:
        blocks.append("FEW_SHOT_EXAMPLES:\n" + json.dumps(demos, ensure_ascii=False))
    blocks.append(format_claim_block(claim, meta, include_context=False))
    blocks.append("EVIDENCE:\n" + format_evidence(evidence, sentence_chars))
    return "\n\n".join(blocks)


def child_prompt(
    child_claim: str,
    evidence: list[tuple[int, str]],
    demos: list[dict] | None = None,
    sentence_chars: int = 900,
) -> str:
    blocks = [WICE_DEFINITIONS, _read("child_verifier.txt")]
    if demos:
        blocks.append("FEW_SHOT_CHILD_EXAMPLES:\n" + json.dumps(demos, ensure_ascii=False))
    blocks.append(f"SUBCLAIM: {child_claim}")
    blocks.append("EVIDENCE:\n" + format_evidence(evidence, sentence_chars))
    return "\n\n".join(blocks)


def decomposition_prompt(
    claim: str,
    meta: dict | None = None,
    context_aware: bool = False,
) -> str:
    base = _read("decomposition_ctx.txt" if context_aware else "decomposition_claim_only.txt")
    blocks = [base]
    blocks.append(format_claim_block(claim, meta, include_context=context_aware))
    if context_aware:
        blocks.append(
            "First identify unresolved pronouns, dates, ellipsis, and implicit relations in a brief context audit, then output self-contained subclaims."
        )
    return "\n\n".join(blocks)