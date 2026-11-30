"""Evidence packaging for L1–L5 long-document access conditions (v3)."""

from __future__ import annotations

from dataclasses import dataclass

from .common import gold_sets


@dataclass(frozen=True)
class EvidencePack:
    """Ordered evidence units presented to the verifier."""

    mode: str
    sentence_ids: list[int]
    texts: dict[int, str]
    full_pool_size: int
    truncated: bool = False


def expand_neighbors(ids: list[int], pool_size: int, width: int = 1) -> list[int]:
    """L3: include width neighbors on each side in pool order; dedupe preserving order."""
    out: list[int] = []
    seen: set[int] = set()
    for i in ids:
        for j in range(max(0, i - width), min(pool_size, i + width + 1)):
            if j not in seen:
                seen.add(j)
                out.append(j)
    return out


def make_chunks(
    pool_size: int,
    chunk_size: int = 10,
    overlap: int = 2,
) -> list[list[int]]:
    """Contiguous sentence-id chunks (~8–12 sentences, 1–2 overlap)."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")
    step = chunk_size - overlap
    chunks: list[list[int]] = []
    start = 0
    while start < pool_size:
        end = min(pool_size, start + chunk_size)
        chunks.append(list(range(start, end)))
        if end >= pool_size:
            break
        start += step
    return chunks


def oracle_support_ids(row: dict) -> list[int] | None:
    """Minimum annotated positive support set (H3/L5 diagnostic; NS children -> None)."""
    if row.get("label") == "not_supported":
        return None
    sets = gold_sets(row)
    if not sets:
        return None
    return sorted(min(sets, key=lambda s: (len(s), sorted(s))))


def pack_full_pool(evidence: list[str]) -> EvidencePack:
    """L1: entire per-record sentence pool."""
    texts = {i: s for i, s in enumerate(evidence)}
    return EvidencePack("L1_full", list(texts), texts, len(evidence))


def pack_topk(ids: list[int], evidence: list[str]) -> EvidencePack:
    """L2: existing Top-K sentence retrieval."""
    texts = {i: evidence[i] for i in ids}
    return EvidencePack("L2_topk", ids, texts, len(evidence))


def pack_neighbors(
    ids: list[int], evidence: list[str], width: int = 1
) -> EvidencePack:
    """L3: Top-K plus adjacent sentences in source order."""
    expanded = expand_neighbors(ids, len(evidence), width=width)
    texts = {i: evidence[i] for i in expanded}
    return EvidencePack("L3_neighbors", expanded, texts, len(evidence))


def pack_chunk_ids(
    chunk_sentence_ids: list[int], evidence: list[str], tag: str
) -> EvidencePack:
    """L4 automatic chunks or L5 oracle chunks (caller selects chunk IDs)."""
    texts = {i: evidence[i] for i in chunk_sentence_ids}
    return EvidencePack(tag, chunk_sentence_ids, texts, len(evidence))