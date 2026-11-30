"""Exact sentence ranking within the supplied candidate evidence pool."""

import math, re
import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from .common import ROOT, digest, gold_sets

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25(
    query: str, evidence: list[str], k1: float = 1.5, b: float = 0.75
) -> list[int]:
    corpus = [tokens(s) or ["__empty__"] for s in evidence]
    scores = BM25Okapi(corpus, k1=k1, b=b).get_scores(tokens(query))
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(rankings: list[list[int]], constant: int = 60) -> list[int]:
    scores = {i: 0.0 for i in rankings[0]}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (constant + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


class Retriever:
    def __init__(self, model_path: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.settings = yaml.safe_load((ROOT / "configs/base.yaml").read_text())[
            "retrieval"
        ]
        self.config_hash = digest(
            {
                "retrieval": self.settings,
                "embedding_revision": (ROOT / "models/bge_revision.txt")
                .read_text()
                .strip(),
                "query_prefix": QUERY_PREFIX,
            }
        )
        torch.set_num_threads(8)
        self.model = SentenceTransformer(
            model_path or str(ROOT / "models/bge"), device="cpu", local_files_only=True
        )

    def rank(self, query: str, evidence: list[str]) -> dict[str, list[int]]:
        cache = ROOT / "data/processed/embeddings"
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (
            digest(
                {
                    "texts": evidence,
                    "model": "bge-small-en-v1.5",
                    "revision": (ROOT / "models/bge_revision.txt").read_text().strip(),
                }
            )
            + ".npy"
        )
        if path.exists():
            vecs = np.load(path)
        else:
            vecs = self.model.encode(
                evidence,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            np.save(path, vecs)
        q = self.model.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = vecs @ q
        dense = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        lexical = bm25(
            query, evidence, self.settings["bm25_k1"], self.settings["bm25_b"]
        )
        return {
            "bm25": lexical,
            "dense": dense,
            "hybrid": rrf([lexical, dense], self.settings["rrf_constant"]),
        }


def metrics(ranking: list[int], row: dict, k: int = 5) -> dict | None:
    sets = gold_sets(row)
    if not sets:
        return None
    top = set(ranking[:k])
    union = set.union(*sets)
    recall = max(len(top & s) / len(s) for s in sets)
    # P@K is annotated-positive precision, not exhaustive semantic relevance.
    precision = len(top & union) / min(k, len(ranking))
    hit = any(s <= top for s in sets)
    reciprocal = max((1 / (ranking.index(i) + 1) for i in union), default=0.0)
    ndcg = []
    for s in sets:
        dcg = sum((1 / math.log2(j + 2)) for j, i in enumerate(ranking[:k]) if i in s)
        ideal = sum(1 / math.log2(j + 2) for j in range(min(k, len(s))))
        ndcg.append(dcg / ideal)
    return {
        "recall@5": recall,
        "hit@5": float(hit),
        "annotated_precision@5": precision,
        "mrr": reciprocal,
        "ndcg@5": max(ndcg),
    }
