"""Evidence ID selection for H3 and L1–L5."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import gold_sets
from src.evidence_access import expand_neighbors, make_chunks
from src.oracle_eligibility import oracle_evidence_eligible


def h3_child_evidence_ids(child: dict, parent_row: dict, k: int = 5) -> list[int]:
    row = {
        "gold_label": child["gold_label"],
        "supporting_sentences": child.get("supporting_sentences", []),
    }
    fallback = list(parent_row["evidence_ids"])[:k]
    if not oracle_evidence_eligible(row):
        return fallback
    sets = gold_sets(row)
    if not sets:
        return fallback
    oracle = sorted(min(sets, key=lambda s: (len(s), sorted(s))))
    if len(oracle) >= k:
        return oracle[:k]
    extra = [i for i in fallback if i not in oracle]
    return oracle + extra[: max(0, k - len(oracle))]


def parent_oracle_ids(parent_row: dict, k: int = 5) -> list[int]:
    fallback = list(parent_row["evidence_ids"])[:k]
    if parent_row["gold_label"] == "not_supported":
        return fallback
    sets = gold_sets(parent_row)
    if not sets:
        return fallback
    oracle = sorted(min(sets, key=lambda s: (len(s), sorted(s))))
    if len(oracle) >= k:
        return oracle[:k]
    extra = [i for i in fallback if i not in oracle]
    return oracle + extra[: max(0, k - len(oracle))]


def l_condition_evidence_ids(
    condition: str,
    parent_row: dict,
    retriever,
    protocol: dict,
    max_pool: int = 120,
) -> tuple[list[int], dict]:
    """Return sentence ids and metadata (truncated, mode)."""
    evidence = parent_row["evidence"]
    n = len(evidence)
    ret = protocol.get("retrieval") or {}
    k = int(ret.get("k_parent", 5))
    top = list(parent_row["evidence_ids"])
    meta = {"mode": condition, "truncated": False, "pool_size": n}

    if condition == "L1":
        ids = list(range(min(n, max_pool)))
        meta["truncated"] = n > max_pool
        return ids, meta
    if condition == "L2":
        return top[:k], meta
    if condition == "L3":
        width = int(ret.get("neighbor_width", 1))
        return expand_neighbors(top[:k], n, width=width), meta
    if condition == "L4":
        chunk_size = int(ret.get("chunk_size", 10))
        overlap = int(ret.get("chunk_overlap", 2))
        chunks = make_chunks(n, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return top[:k], meta
        ranking = retriever.rank(parent_row["claim"], evidence)["hybrid"]
        best = max(
            chunks,
            key=lambda ch: sum(1 / (60 + ranking.index(i) + 1) for i in ch if i in ranking),
        )
        meta["chunk_index"] = chunks.index(best)
        return best, meta
    if condition == "L5":
        ids = parent_oracle_ids(parent_row, k=k)
        width = int(ret.get("neighbor_width", 1))
        if len(ids) < k:
            ids = expand_neighbors(ids, n, width=width)[: max(k, len(ids))]
        meta["oracle_diagnostic"] = True
        return ids, meta
    raise ValueError(f"unknown L condition {condition}")