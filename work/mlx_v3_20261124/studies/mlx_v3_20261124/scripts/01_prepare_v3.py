#!/usr/bin/env python3
"""Build v3 input tables: parents with meta, gold-child index, Train few-shot pools."""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import LABELS, append, load, read_jsonl, sample, write_json

PS_QUALIFIER = re.compile(
    r"\b(\d{4}|\d{1,2}%|percent|million|billion|thousand|only|just|approximately|about|nearly|exactly|before|after|since|until)\b",
    re.I,
)


def parent_id_from_subclaim(meta_id: str) -> str:
    return meta_id.rsplit("-", 1)[0] if "-" in meta_id else meta_id


def load_confirmation_ids() -> set[str]:
    manifest = json.loads((S / "data/split_manifest.json").read_text())
    return set(manifest["confirmation_ids"])


def load_retrieval_dev() -> dict[str, dict]:
    path = R / "results/raw/retrieval_claim_dev.jsonl"
    return {r["example_id"]: r for r in read_jsonl(path)}


def build_parent_table(split: str) -> list[dict]:
    parents = {r["meta"]["id"]: r for r in load("claim", split)}
    retrieval = load_retrieval_dev() if split == "dev" else {}
    rows = []
    for pid, row in sorted(parents.items()):
        meta = row["meta"]
        rec = {
            "example_id": pid,
            "parent_id": pid,
            "split": split,
            "claim": row["claim"],
            "gold_label": row["label"],
            "meta": {
                "claim_title": meta.get("claim_title", ""),
                "claim_section": meta.get("claim_section", ""),
                "claim_context": meta.get("claim_context", ""),
            },
            "evidence": row["evidence"],
            "supporting_sentences": row.get("supporting_sentences", []),
        }
        if pid in retrieval:
            r = retrieval[pid]
            ids = r["rankings"]["hybrid"][:5]
            rec["evidence_ids"] = ids
            rec["evidence_texts"] = {str(i): row["evidence"][i] for i in ids}
        rows.append(rec)
    return rows


def build_gold_children(split: str) -> dict[str, list[dict]]:
    """Gold child texts for verification units; labels/support kept for evaluation only."""
    out: dict[str, list[dict]] = defaultdict(list)
    for row in load("subclaim", split):
        pid = parent_id_from_subclaim(row["meta"]["id"])
        out[pid].append(
            {
                "child_id": row["meta"]["id"],
                "text": row["claim"],
                "gold_label": row["label"],
                "supporting_sentences": row.get("supporting_sentences", []),
            }
        )
    for pid in out:
        out[pid].sort(key=lambda x: x["child_id"])
    return dict(out)


def _is_ps_qualifier_example(claim: str, label: str) -> bool:
    return label == "partially_supported" and bool(PS_QUALIFIER.search(claim))


def select_few_shot(
    split: str = "train",
    per_label_parent: int = 2,
    per_label_child: int = 2,
    seed_parent: int = 42,
    seed_child: int = 43,
) -> dict:
    """Balanced Train-only demos; excludes 200-parent confirmation holdout."""
    blocked = load_confirmation_ids()
    train_parents = [
        r for r in load("claim", split) if r["meta"]["id"] not in blocked
    ]
    train_children = [
        r
        for r in load("subclaim", split)
        if parent_id_from_subclaim(r["meta"]["id"]) not in blocked
    ]
    parent_demos = []
    for label in LABELS:
        pool = [r for r in train_parents if r["label"] == label]
        rng = __import__("random").Random(seed_parent + hash(label) % 1000)
        rng.shuffle(pool)
        for r in pool[:per_label_parent]:
            parent_demos.append(
                {
                    "claim": r["claim"],
                    "label": r["label"],
                    "role": "parent",
                    "meta_id": r["meta"]["id"],
                }
            )
    child_demos = []
    for label in LABELS:
        pool = [r for r in train_children if r["label"] == label]
        rng = __import__("random").Random(seed_child + hash(label) % 1000)
        if label == "partially_supported":
            qual = [r for r in pool if _is_ps_qualifier_example(r["claim"], r["label"])]
            rest = [r for r in pool if r not in qual]
            rng.shuffle(qual)
            rng.shuffle(rest)
            picks = (qual[:per_label_child] + rest)[:per_label_child]
            if qual and not any(_is_ps_qualifier_example(r["claim"], r["label"]) for r in picks):
                picks = [qual[0]] + picks[1:]
        else:
            rng.shuffle(pool)
            picks = pool[:per_label_child]
        for r in picks:
            child_demos.append(
                {
                    "subclaim": r["claim"],
                    "label": r["label"],
                    "role": "child",
                    "meta_id": r["meta"]["id"],
                    "parent_id": parent_id_from_subclaim(r["meta"]["id"]),
                    "ps_qualifier_example": _is_ps_qualifier_example(
                        r["claim"], r["label"]
                    ),
                }
            )
    overlap_confirm = [
        d["meta_id"].split("-")[0] if d["role"] == "child" else d["meta_id"]
        for d in parent_demos + child_demos
        if (
            d["meta_id"].split("-")[0] if d["role"] == "child" else d["meta_id"]
        )
        in blocked
    ]
    if overlap_confirm:
        raise RuntimeError(f"few-shot overlaps confirmation ids: {overlap_confirm}")
    return {
        "parent_examples": sorted(parent_demos, key=lambda x: x["meta_id"]),
        "child_examples": sorted(child_demos, key=lambda x: x["meta_id"]),
        "class_distribution": {
            "parent": dict(Counter(d["label"] for d in parent_demos)),
            "child": dict(Counter(d["label"] for d in child_demos)),
        },
        "ps_qualifier_child_n": sum(
            1 for d in child_demos if d.get("ps_qualifier_example")
        ),
        "excluded_confirmation_parents_n": len(blocked),
        "aggregation_rules_text": (
            "[S,S]->S; [NS,NS]->NS; [S,NS]->PS; [S,PS]->PS; [PS,PS]->PS; any other mix->PS"
        ),
        "source_split": split,
        "policy": "Train only; separate parent vs child pools; no Dev/confirmation",
    }


def build_pilot_parent_manifest(parents_dev: list[dict], n: int = 25, seed: int = 44) -> dict:
    """Label-stratified parent sample (same logic as src.common.sample, keyed by parent_id)."""
    import random

    rng = random.Random(seed)
    groups = [[r for r in parents_dev if r["gold_label"] == lab] for lab in LABELS]
    counts = [int(n * len(g) / len(parents_dev)) for g in groups]
    for j in sorted(
        range(3), key=lambda j: n * len(groups[j]) / len(parents_dev) - counts[j], reverse=True
    )[: n - sum(counts)]:
        counts[j] += 1
    sampled = []
    for group, count in zip(groups, counts):
        rng.shuffle(group)
        sampled.extend(group[:count])
    sampled = sorted(sampled, key=lambda r: r["parent_id"])
    ids = [r["parent_id"] for r in sampled]
    return {
        "name": "stratified_dev_25",
        "split": "dev",
        "n_parents": n,
        "seed": seed,
        "parent_ids": ids,
        "label_distribution": dict(Counter(r["gold_label"] for r in sampled)),
        "sampling": "proportional_label_stratification via src.common.sample",
        "note": "Not first-N JSONL order; fixed seed for H1/H2 parity",
    }


def main():
    data_dir = S / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    parents_dev = build_parent_table("dev")
    out_parents = data_dir / "parents_dev.jsonl"
    if out_parents.exists():
        out_parents.unlink()
    for row in parents_dev:
        append(out_parents, row)
    gold = build_gold_children("dev")
    write_json(data_dir / "gold_children_dev.json", gold)
    fs = select_few_shot("train")
    write_json(data_dir / "few_shot_train.json", fs)
    write_json(
        data_dir / "few_shot_selection_manifest.json",
        {
            **fs,
            "documentation": "docs/few_shot_selection.md",
        },
    )
    pilot = build_pilot_parent_manifest(parents_dev)
    pilot["expected_child_verifier_calls"] = sum(
        len(gold[pid]) for pid in pilot["parent_ids"]
    )
    write_json(data_dir / "pilot_parent_ids_v25.json", pilot)
    write_json(
        data_dir / "prepare_manifest.json",
        {
            "parents_dev": len(parents_dev),
            "parents_with_top5": sum(1 for r in parents_dev if "evidence_ids" in r),
            "gold_parent_count": len(gold),
            "few_shot_parent_n": len(fs["parent_examples"]),
            "few_shot_child_n": len(fs["child_examples"]),
            "pilot_parent_ids": pilot["parent_ids"],
        },
    )
    print("Wrote parents_dev.jsonl, gold_children_dev.json, few_shot_train.json, pilot_parent_ids_v25.json")


if __name__ == "__main__":
    main()