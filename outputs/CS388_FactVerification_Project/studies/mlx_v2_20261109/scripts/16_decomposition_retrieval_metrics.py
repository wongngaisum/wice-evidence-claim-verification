"""Parent-aligned retrieval comparison; no generated-child gold alignment or tuning."""

import argparse, json, sys
from pathlib import Path
import numpy as np

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import read_jsonl, load, write_json, LABELS
from src.retrieval import metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "confirmation"], default="dev")
    args = p.parse_args()
    split = args.split
    source = {
        r["meta"]["id"]: r for r in load("claim", "dev" if split == "dev" else "train")
    }
    d1 = {r["parent_id"]: r for r in read_jsonl(S / f"data/common_{split}.jsonl")}
    d2 = {r["parent_id"]: r for r in read_jsonl(S / f"data/decomposed_{split}.jsonl")}
    expected = 349 if split == "dev" else 200
    assert len(d1) == len(d2) == expected and d1.keys() == d2.keys(), (
        "Complete identical parent cohorts required"
    )
    scored = {}
    exports = {"D1": [], "D2": []}
    for i in sorted(d1):
        a = d1[i]
        b = d2[i]
        assert a["pool_hash"] == b["pool_hash"] and a["claim"] == b["claim"]
        rank = b["fused_rankings"]
        assert set(rank) == set(range(len(source[i]["evidence"]))) and len(rank) == len(
            source[i]["evidence"]
        )
        assert rank[:5] == b["evidence_ids"] and len(set(b["evidence_ids"])) == len(
            b["evidence_ids"]
        )
        mb = metrics(rank, source[i])
        assert mb == b["retrieval_metrics"]
        ma = metrics(a["full_rankings"]["hybrid"], source[i])
        exports["D1"].append(
            {
                "parent_id": i,
                "split": split,
                "query_mode": "whole_parent",
                "queries": [a["claim"]],
                "rankings": a["full_rankings"],
                "evidence_ids": a["evidence_ids"],
                "pool_hash": a["pool_hash"],
                "retrieval_metrics": ma,
            }
        )
        exports["D2"].append(
            {
                "parent_id": i,
                "split": split,
                "query_mode": "generated_units_then_RRF",
                "queries": b["queries"],
                "rankings": {"hybrid_fused": rank},
                "evidence_ids": b["evidence_ids"],
                "pool_hash": b["pool_hash"],
                "decomposition_fallback": b["decomposition_fallback"],
                "retrieval_metrics": mb,
            }
        )
        if ma is not None:
            scored[i] = {"D1": ma, "D2": mb, "label": source[i]["label"]}
    summary = {
        "n_parents": expected,
        "n_annotated_targets": len(scored),
        "metrics": {
            k: float(np.mean([r["D2"][k] for r in scored.values()]))
            for k in next(iter(scored.values()))["D2"]
        },
        "decomposition_fallbacks": sum(
            r["decomposition_fallback"] for r in d2.values()
        ),
        "mean_queries": sum(r["query_count"] for r in d2.values()) / expected,
        "target_unit": "parent support sets; no invented generated-child annotation mapping",
    }
    write_json(S / f"results/metrics/retrieval_D2_{split}.json", summary)
    groups = {}
    for group in [
        "all_nonempty_annotations",
        "supported_or_partially_supported",
    ] + LABELS:
        ids = [
            i
            for i, r in scored.items()
            if group == "all_nonempty_annotations"
            or group == "supported_or_partially_supported"
            and r["label"] != "not_supported"
            or r["label"] == group
        ]
        if not ids:
            continue
        keys = list(scored[ids[0]]["D1"])
        a = np.asarray([[scored[i]["D1"][k] for k in keys] for i in ids])
        b = np.asarray([[scored[i]["D2"][k] for k in keys] for i in ids])
        rng = np.random.default_rng(42)
        changes = b - a
        boot = np.asarray(
            [changes[rng.integers(0, len(ids), len(ids))].mean(0) for _ in range(2000)]
        )
        groups[group] = {
            "n_parents": len(ids),
            "D1": dict(zip(keys, a.mean(0).tolist())),
            "D2": dict(zip(keys, b.mean(0).tolist())),
            "paired_D2_minus_D1": dict(zip(keys, changes.mean(0).tolist())),
            "paired_parent_bootstrap_ci95": {
                k: np.quantile(boot[:, j], [0.025, 0.975]).tolist()
                for j, k in enumerate(keys)
            },
            "complete_set_hits_gained": sum(
                scored[i]["D1"]["hit@5"] == 0 and scored[i]["D2"]["hit@5"] == 1
                for i in ids
            ),
            "complete_set_hits_lost": sum(
                scored[i]["D1"]["hit@5"] == 1 and scored[i]["D2"]["hit@5"] == 0
                for i in ids
            ),
        }
    out = {
        "split": split,
        "n_parents": expected,
        "groups": groups,
        "bootstrap_seed": 42,
        "bootstrap_replicates": 2000,
        "resampling_unit": "parent",
        "scope": "Retrieval only; downstream classification requires the frozen Dev-selected common prompt/verifier. Empty support annotations excluded; nonempty not_supported targets measure annotation coverage, not entailment. Positive-label-only diagnostics are separate.",
        "decomposition_fallbacks": summary["decomposition_fallbacks"],
        "mean_effective_queries": summary["mean_queries"],
        "fallback_top5_identical_to_D1": sum(
            r["decomposition_fallback"] and r["evidence_ids"] == d1[i]["evidence_ids"]
            for i, r in d2.items()
        ),
    }
    for mode, records in exports.items():
        target = S / f"results/processed/retrieval_{mode}_{split}.jsonl"
        if target.exists():
            assert read_jsonl(target) == records, (
                "Preserving different existing retrieval outputs"
            )
        else:
            target.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            )
    write_json(
        S / f"results/metrics/decomposition_retrieval_comparison_{split}.json", out
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
