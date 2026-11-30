"""Reuse verified Dev rankings; build only new confirmation/smoke rankings."""

import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
from src.common import load, read_jsonl, append, digest, write_json
from src.retrieval import Retriever, metrics


def main():
    manifest = json.loads((STUDY / "data/split_manifest.json").read_text())
    old = {
        r["example_id"]: r
        for r in read_jsonl(ROOT / "results/raw/retrieval_claim_dev.jsonl")
    }
    retriever = None
    for split, rows in [
        ("dev", load("claim", "dev")),
        (
            "confirmation",
            [
                r
                for r in load("claim", "train")
                if r["meta"]["id"] in manifest["confirmation_ids"]
            ],
        ),
        (
            "smoke",
            [
                r
                for r in load("claim", "train")
                if r["meta"]["id"] in manifest["smoke_ids"]
            ],
        ),
    ]:
        path = STUDY / f"data/inputs_{split}.jsonl"
        done = {r["example_id"] for r in read_jsonl(path, recover_trailing=True)}
        retrieval_scores = []
        for index, row in enumerate(rows):
            eid = row["meta"]["id"]
            if eid in done:
                continue
            if split == "dev":
                rankings = old[eid]["rankings"]
            else:
                if retriever is None:
                    retriever = Retriever()
                rankings = retriever.rank(row["claim"], row["evidence"])
            ids = rankings["hybrid"][:5]
            append(
                path,
                {
                    "example_id": eid,
                    "parent_id": eid,
                    "split": split,
                    "claim": row["claim"],
                    "gold_label": row["label"],
                    "pool_hash": digest(row["evidence"]),
                    "evidence_ids": ids,
                    "evidence_texts": {str(i): row["evidence"][i][:900] for i in ids},
                    "full_rankings": rankings,
                    "source_dataset_split": "dev" if split == "dev" else "train",
                    "supporting_sets": row["supporting_sentences"],
                    "truncated_ids": [i for i in ids if len(row["evidence"][i]) > 900],
                },
            )
            print("EVIDENCE", split, index + 1, len(rows), eid, flush=True)
        saved = read_jsonl(path)
        assert len(saved) == len(rows) and len({r["example_id"] for r in saved}) == len(
            rows
        )
        source = {r["meta"]["id"]: r for r in rows}
        for r in saved:
            score = metrics(r["full_rankings"]["hybrid"], source[r["example_id"]])
            if score:
                retrieval_scores.append(score)
        write_json(
            STUDY / f"results/metrics/retrieval_D1_{split}.json",
            {
                "n_parents": len(rows),
                "n_annotated_targets": len(retrieval_scores),
                "metrics": {
                    k: sum(s[k] for s in retrieval_scores) / len(retrieval_scores)
                    for k in retrieval_scores[0]
                },
                "pool": "per-record supplied sentences, not a global corpus or web search",
            },
        )


if __name__ == "__main__":
    main()
