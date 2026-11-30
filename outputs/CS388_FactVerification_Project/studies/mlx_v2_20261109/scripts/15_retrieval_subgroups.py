"""Validate and reuse historical Dev rankings; report annotation-aware subgroups."""

import csv, json, sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import load, read_jsonl, write_json, gold_sets, LABELS
from src.retrieval import metrics

parents = {r["meta"]["id"]: r for r in load("claim", "dev")}
rankings = {
    r["example_id"]: r for r in read_jsonl(R / "results/raw/retrieval_claim_dev.jsonl")
}
assert set(parents) == set(rankings) and len(parents) == 349
old = json.loads((R / "results/metrics/retrieval_claim_dev.json").read_text())
groups = {}
for group in ["all_nonempty_annotations", "supported_or_partially_supported"] + LABELS:
    ids = [
        i
        for i, r in parents.items()
        if gold_sets(r)
        and (
            group == "all_nonempty_annotations"
            or group == "supported_or_partially_supported"
            and r["label"] != "not_supported"
            or group == r["label"]
        )
    ]
    groups[group] = {}
    for method in ["bm25", "dense", "hybrid"]:
        values = []
        for i in ids:
            row = rankings[i]
            assert row["query"] == parents[i]["claim"], (
                "Historical query differs from parent claim"
            )
            rank = row["rankings"][method]
            assert len(rank) == len(parents[i]["evidence"]) and set(rank) == set(
                range(len(rank))
            )
            values.append(metrics(rank, parents[i]))
        groups[group][method] = {
            "n_parents": len(ids),
            "metrics": {k: sum(v[k] for v in values) / len(values) for k in values[0]},
        }
report = {
    "n_total_parents": 349,
    "nonempty_annotation_counts": {
        l: sum(r["label"] == l and bool(gold_sets(r)) for r in parents.values())
        for l in LABELS
    },
    "groups": groups,
    "source": "Preserved complete original-parent Dev rankings, same per-record candidate pools",
    "notes": [
        "Recall maximizes coverage across alternative nonempty released evidence sets; Hit requires one entire set.",
        "Annotated precision does not assume that unannotated passages are irrelevant.",
        "Thirteen not_supported parents have nonempty released annotations. Coverage of those annotations is not entailment; positive-label-only metrics are reported separately.",
        "No new LLM calls or test selection.",
    ],
}
for method, values in groups["all_nonempty_annotations"].items():
    assert values["n_parents"] == old[f"original/{method}"]["n"]
    assert all(
        abs(value - old[f"original/{method}"][key]) < 1e-12
        for key, value in values["metrics"].items()
    ), "Historical retrieval metric mismatch"
path = S / "results/metrics/verified_retrieval_subgroups_dev.json"
if path.exists():
    assert json.loads(path.read_text()) == report
else:
    write_json(path, report)
with (S / "results/tables/retrieval_subgroups_dev.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "subgroup",
            "method",
            "n_parents",
            "recall@5",
            "hit@5",
            "annotated_precision@5",
            "mrr",
            "ndcg@5",
        ]
    )
    for group, m in groups.items():
        for method, r in m.items():
            w.writerow(
                [group, method, r["n_parents"]]
                + [
                    r["metrics"][k]
                    for k in [
                        "recall@5",
                        "hit@5",
                        "annotated_precision@5",
                        "mrr",
                        "ndcg@5",
                    ]
                ]
            )
for method, r in groups["all_nonempty_annotations"].items():
    print(method, json.dumps(r))
print(
    "Positive-label-only targets",
    groups["supported_or_partially_supported"]["hybrid"]["n_parents"],
)
