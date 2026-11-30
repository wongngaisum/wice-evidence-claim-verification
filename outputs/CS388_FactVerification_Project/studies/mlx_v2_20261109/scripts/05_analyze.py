"""Parent-level scores, frozen Dev selection and ensemble error diversity."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
from src.common import LABELS, read_jsonl, write_json, append, digest

ALIASES = ["qwen", "llama", "mistral", "deepseek", "gemma"]
PRIORITY = sorted(LABELS)


def metric(rows):
    assert len({r["parent_id"] for r in rows}) == len(rows), (
        "Only one sample per parent is permitted"
    )
    y = [r["gold_label"] for r in rows]
    p = [r.get("prediction") or "__invalid__" for r in rows]
    report = classification_report(
        y, p, labels=LABELS, output_dict=True, zero_division=0
    )
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(a == b for a, b in zip(y, p)) / n,
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {l: report[l] for l in LABELS},
        "confusion_labels": LABELS + ["__invalid__"],
        "confusion_matrix": confusion_matrix(
            y, p, labels=LABELS + ["__invalid__"]
        ).tolist(),
        "invalid_predictions": p.count("__invalid__"),
        "instruction_noncompliance": sum(bool(r.get("adherence_issues")) for r in rows),
        **{
            k: sum(r.get(k, 0) for r in rows)
            for k in ["model_calls", "new_model_calls", "input_tokens", "output_tokens"]
        },
        **{
            k + "_per_parent": sum(r.get(k, 0) for r in rows) / n
            for k in ["model_calls", "input_tokens", "output_tokens"]
        },
    }


def fast_f1(y, p):
    cm = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    tp = np.diag(cm)[:3]
    den = cm[:3, :].sum(1) + cm[:, :3].sum(0)
    return float(np.divide(2 * tp, den, out=np.zeros(3), where=den != 0).mean())


def paired(a, b, replicates=2000):
    ma = {r["parent_id"]: r for r in a}
    mb = {r["parent_id"]: r for r in b}
    assert ma.keys() == mb.keys(), "Paired comparison requires identical parent IDs"
    ids = sorted(ma)
    assert all(ma[i]["gold_label"] == mb[i]["gold_label"] for i in ids), (
        "Paired gold labels differ"
    )
    code = {l: i for i, l in enumerate(LABELS)}
    y = np.array([code[ma[i]["gold_label"]] for i in ids])
    p = np.array([code.get(ma[i].get("prediction"), 3) for i in ids])
    q = np.array([code.get(mb[i].get("prediction"), 3) for i in ids])
    correct = p == y
    new = q == y
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(replicates):
        sample = rng.integers(0, len(ids), len(ids))
        deltas.append(
            [
                float(
                    (q[sample] == y[sample]).mean() - (p[sample] == y[sample]).mean()
                ),
                fast_f1(y[sample], q[sample]) - fast_f1(y[sample], p[sample]),
            ]
        )
    d = np.asarray(deltas)
    return {
        "n_parents": len(ids),
        "resampling_unit": "parent; all child information remains grouped",
        "bootstrap_replicates": replicates,
        "accuracy_delta": float(new.mean() - correct.mean()),
        "macro_f1_delta": fast_f1(y, q) - fast_f1(y, p),
        "accuracy_delta_ci95": np.quantile(d[:, 0], [0.025, 0.975]).tolist(),
        "macro_f1_delta_ci95": np.quantile(d[:, 1], [0.025, 0.975]).tolist(),
        "successful_corrections": int((~correct & new).sum()),
        "overcorrections": int((correct & ~new).sum()),
        "baseline_correct": int(correct.sum()),
        "overcorrection_rate": float((correct & ~new).sum() / correct.sum())
        if correct.any()
        else None,
    }


def rows(name):
    return read_jsonl(S / f"results/raw/{name}.jsonl")


def save_rows(name, records):
    path = S / f"results/raw/{name}.jsonl"
    old = read_jsonl(path, recover_trailing=True)
    assert old == records[: len(old)], f"Existing derived rows changed: {name}"
    for r in records[len(old) :]:
        append(path, r)


def elect(members, weights=None):
    names = list(members)
    maps = {m: {r["parent_id"]: r for r in rr} for m, rr in members.items()}
    ids = sorted(maps[names[0]])
    assert all(set(x) == set(ids) for x in maps.values())
    out = []
    for eid in ids:
        rr = [maps[m][eid] for m in names]
        assert len({r["gold_label"] for r in rr}) == 1, (
            "Ensemble members have inconsistent gold labels"
        )
        predictions = [r.get("prediction") for r in rr]
        tie = False
        scores = {l: 0.0 for l in LABELS}
        if any(p not in LABELS for p in predictions):
            prediction = None
        else:
            for m, p in zip(names, predictions):
                scores[p] += weights[m] if weights else 1.0
            top = max(scores.values())
            leaders = [l for l in PRIORITY if abs(scores[l] - top) <= 1e-12]
            tie = len(leaders) > 1
            prediction = leaders[0]
        out.append(
            {
                "example_id": eid,
                "parent_id": eid,
                "dataset": "WiCE",
                "split": rr[0]["split"],
                "gold_label": rr[0]["gold_label"],
                "prediction": prediction,
                "members": dict(zip(names, predictions)),
                "vote_scores": scores,
                "tied": tie,
                "weights": weights,
                "model_calls": sum(r["model_calls"] for r in rr),
                "new_model_calls": 0,
                "input_tokens": sum(r["input_tokens"] for r in rr),
                "output_tokens": sum(r["output_tokens"] for r in rr),
                "cache_keys": sorted({k for r in rr for k in r["cache_keys"]}),
                "voting_llm_calls": 0,
            }
        )
    return out


def diversity(members, ensemble, split, best):
    names = list(members)
    maps = {m: {r["parent_id"]: r for r in rr} for m, rr in members.items()}
    ids = sorted(maps[names[0]])
    predictions = np.array(
        [[maps[m][i].get("prediction") or "__invalid__" for m in names] for i in ids]
    )
    gold = np.array([maps[names[0]][i]["gold_label"] for i in ids])
    correct = predictions == gold[:, None]
    disagreement = {}
    valid_disagreement = {}
    valid_pair_counts = {}
    correlation = {}
    for j, m in enumerate(names):
        disagreement[m] = {}
        valid_disagreement[m] = {}
        valid_pair_counts[m] = {}
        correlation[m] = {}
        for k, n in enumerate(names):
            disagreement[m][n] = float((predictions[:, j] != predictions[:, k]).mean())
            valid = (predictions[:, j] != "__invalid__") & (
                predictions[:, k] != "__invalid__"
            )
            valid_pair_counts[m][n] = int(valid.sum())
            valid_disagreement[m][n] = (
                float((predictions[valid, j] != predictions[valid, k]).mean())
                if valid.any()
                else None
            )
            correlation[m][n] = (
                float(
                    np.corrcoef(
                        correct[:, j].astype(float), correct[:, k].astype(float)
                    )[0, 1]
                )
                if correct[:, j].std() and correct[:, k].std()
                else None
            )
    em = {r["parent_id"]: r for r in ensemble}
    unique = {
        m: int((correct[:, j] & (correct.sum(1) == 1)).sum())
        for j, m in enumerate(names)
    }
    loo = {}
    marginal = {}
    for m in names:
        rr = elect({n: v for n, v in members.items() if n != m})
        save_rows(f"C_loo_without_{m}_{split}", rr)
        loo[m] = metric(rr)
        lm = {r["parent_id"]: r for r in rr}
        marginal[m] = {
            "full_correct_loo_wrong": sum(
                em[i]["prediction"] == em[i]["gold_label"]
                and lm[i]["prediction"] != lm[i]["gold_label"]
                for i in ids
            ),
            "loo_correct_full_wrong": sum(
                lm[i]["prediction"] == lm[i]["gold_label"]
                and em[i]["prediction"] != em[i]["gold_label"]
                for i in ids
            ),
            "full_minus_loo_macro_f1": metric(ensemble)["macro_f1"]
            - loo[m]["macro_f1"],
        }
    transitions = {m: paired(rr, ensemble) for m, rr in members.items()}
    valid_ids = {
        eid
        for eid in ids
        if all(maps[m][eid].get("prediction") in LABELS for m in names)
    }
    validity_diagnostic = {
        "n_all_models_valid": len(valid_ids),
        "n_at_least_one_invalid": len(ids) - len(valid_ids),
        "invalid_parent_counts_by_model": {
            m: sum(maps[m][eid].get("prediction") not in LABELS for eid in ids)
            for m in names
        },
        "interpretation": "Primary results retain every parent and count invalid outputs as wrong. This conditional diagnostic uses the identical all-five-valid subset for every individual and the full ensemble; it is selected by output validity and is not an independent evaluation.",
    }
    if valid_ids:
        validity_diagnostic["conditional_metrics"] = {
            m: metric([maps[m][eid] for eid in sorted(valid_ids)]) for m in names
        }
        validity_diagnostic["conditional_metrics"]["plurality"] = metric(
            [em[eid] for eid in sorted(valid_ids)]
        )
    report = {
        "split": split,
        "n_parents": len(ids),
        "models": names,
        "format_validity_diagnostic": validity_diagnostic,
        "pairwise_prediction_disagreement": disagreement,
        "disagreement_note": "All-parent output disagreement includes the explicit invalid-output sentinel. Valid-label-only disagreement and its pair-specific denominator are also reported; invalid outputs are not a fourth WiCE label.",
        "pairwise_valid_label_disagreement": valid_disagreement,
        "pairwise_valid_label_counts": valid_pair_counts,
        "pairwise_correctness_correlation": correlation,
        "correlation_note": "Error/error correlation equals correctness/correctness correlation. Undefined constant-vector correlations are null.",
        "unique_correct_predictions": unique,
        "leave_one_out": loo,
        "marginal_voting_contribution": marginal,
        "individual_to_ensemble": transitions,
        "tied_plurality_predictions": sum(r["tied"] for r in ensemble),
        "nonunanimous_rate": float(np.mean([len(set(x)) > 1 for x in predictions])),
        "best_selected_individual": best,
        "strongest_observed_individual": max(
            names, key=lambda m: metric(members[m])["macro_f1"]
        ),
        "unique_correct_meaning": "A unique correct vote need not win a plurality; correctness is always checked against gold.",
    }
    write_json(S / f"results/metrics/diversity_{split}.json", report)
    per_parent = []
    for i, eid in enumerate(ids):
        wrong_votes = Counter(p for p in predictions[i] if p in LABELS and p != gold[i])
        per_parent.append(
            {
                "parent_id": eid,
                "gold_label": gold[i].item()
                if hasattr(gold[i], "item")
                else str(gold[i]),
                "predictions": dict(zip(names, predictions[i].tolist())),
                "correct": dict(zip(names, correct[i].tolist())),
                "number_correct_models": int(correct[i].sum()),
                "wrong_label_vote_counts": dict(wrong_votes),
                "at_least_three_share_wrong_label": any(
                    n >= 3 for n in wrong_votes.values()
                ),
                "unique_correct_models": [
                    names[j]
                    for j in range(len(names))
                    if correct[i, j] and correct[i].sum() == 1
                ],
                "ensemble_prediction": em[eid]["prediction"],
                "ensemble_correct": bool(em[eid]["prediction"] == gold[i]),
                "tie": em[eid]["tied"],
                "unanimous_wrong": len(set(predictions[i])) == 1
                and not correct[i].any(),
            }
        )
    write_json(S / f"results/metrics/per_parent_diversity_{split}.json", per_parent)
    import csv

    for label, data in [
        ("disagreement", disagreement),
        ("valid_label_disagreement", valid_disagreement),
        ("valid_label_pair_counts", valid_pair_counts),
        ("error_correlation", correlation),
    ]:
        with (S / f"results/tables/{label}_{split}.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["model"] + names)
            for m in names:
                w.writerow([m] + [data[m][n] for n in names])
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--final", action="store_true")
    a = parser.parse_args()
    names = [f"D1_{c}_{m}_dev" for m in ALIASES for c in ["A1", "A2", "A3", "A4"]]
    completed = {n: len(rows(n)) for n in names}
    write_json(
        S / "docs/experiment_status.json",
        {
            "expected_each": 349,
            "A_counts": completed,
            "A_complete": all(n == 349 for n in completed.values()),
        },
    )
    if not all(n == 349 for n in completed.values()):
        print("Experiment A incomplete", completed)
        return
    dev_ids = {r["parent_id"] for r in read_jsonl(S / "data/common_dev.jsonl")}
    assert len(dev_ids) == 349
    assert all({r["parent_id"] for r in rows(name)} == dev_ids for name in names), (
        "Dev cohort mismatch"
    )
    metrics = {n: metric(rows(n)) for n in names}
    means = {
        c: sum(metrics[f"D1_{c}_{m}_dev"]["macro_f1"] for m in ALIASES) / 5
        for c in ["A1", "A2", "A3", "A4"]
    }
    condition = sorted(means, key=lambda c: (-means[c], c))[0]
    family = {m: rows(f"D1_{condition}_{m}_dev") for m in ALIASES}
    best = sorted(ALIASES, key=lambda m: (-metric(family[m])["macro_f1"], m))[0]
    scores = {m: metric(rr)["macro_f1"] for m, rr in family.items()}
    total = sum(scores.values())
    weights = {m: scores[m] / total if total else 0.2 for m in ALIASES}
    selection = {
        "selection_split": "Dev349",
        "common_condition": condition,
        "mean_macro_f1": means,
        "best_individual": best,
        "individual_dev_macro_f1": scores,
        "weights": weights,
        "tie_priority": PRIORITY,
        "primary_ensemble": "equal-weight plurality",
        "secondary_ensemble": "Dev-Macro-F1 weights",
        "confirmation_ids_hash": digest(
            json.loads((S / "data/split_manifest.json").read_text())["confirmation_ids"]
        ),
        "dev_prediction_hashes": {
            n: hashlib.sha256((S / f"results/raw/{n}.jsonl").read_bytes()).hexdigest()
            for n in names
        },
    }
    sp = S / "configs/selection_lock.json"
    if sp.exists():
        assert json.loads(sp.read_text()) == selection, (
            "Cannot change selection after confirmation freeze"
        )
    elif a.select:
        write_json(sp, selection)
    else:
        raise ValueError(
            "Use --select to freeze the complete Dev-based selection before confirmation"
        )
    for c in ["A1", "A2", "A3", "A4"]:
        e = elect({m: rows(f"D1_{c}_{m}_dev") for m in ALIASES})
        name = f"B_plurality_{c}_dev"
        save_rows(name, e)
        metrics[name] = metric(e) | {"tied_predictions": sum(r["tied"] for r in e)}
    for split, expected in [("dev", 349), ("confirmation", 200)]:
        members = {m: rows(f"D1_{condition}_{m}_{split}") for m in ALIASES}
        if not all(len(rr) == expected for rr in members.values()):
            continue
        expected_ids = {
            r["parent_id"] for r in read_jsonl(S / f"data/common_{split}.jsonl")
        }
        assert all(
            {r["parent_id"] for r in rr} == expected_ids for rr in members.values()
        ), "Frozen cohort mismatch"
        for m, rr in members.items():
            metrics[f"C_individual_{m}_{split}"] = metric(rr)
        for rule in ["plurality", "weighted"]:
            e = elect(members, weights if rule == "weighted" else None)
            name = f"C_{rule}_{split}"
            save_rows(name, e)
            metrics[name] = metric(e) | {"tied_predictions": sum(r["tied"] for r in e)}
        diversity(members, rows(f"C_plurality_{split}"), split, best)
        write_json(
            S / f"results/metrics/paired_best_vs_ensemble_{split}.json",
            paired(members[best], rows(f"C_plurality_{split}")),
        )
        write_json(
            S / f"results/metrics/paired_best_vs_weighted_{split}.json",
            paired(members[best], rows(f"C_weighted_{split}")),
        )
        write_json(
            S / f"results/metrics/paired_plurality_vs_weighted_{split}.json",
            paired(rows(f"C_plurality_{split}"), rows(f"C_weighted_{split}")),
        )
        for mode, c in [("D1", "closed"), ("D2", condition)]:
            name = f"{mode}_{c}_{best}_{split}"
            rr = rows(name)
            if len(rr) == expected:
                metrics[name] = metric(rr)
                write_json(
                    S / f"results/metrics/paired_{mode}_{c}_{split}.json",
                    paired(members[best], rr),
                )
                if c == "closed":
                    write_json(
                        S / f"results/metrics/paired_closed_to_direct_{split}.json",
                        paired(rr, members[best]),
                    )
        decomp = read_jsonl(S / f"data/decomposed_{split}.jsonl")
        if len(decomp) == expected:
            valid = [
                r["retrieval_metrics"] for r in decomp if r.get("retrieval_metrics")
            ]
            write_json(
                S / f"results/metrics/retrieval_D2_{split}.json",
                {
                    "n_parents": expected,
                    "n_annotated_targets": len(valid),
                    "metrics": {
                        k: sum(x[k] for x in valid) / len(valid) for k in valid[0]
                    },
                    "decomposition_fallbacks": sum(
                        r["decomposition_fallback"] for r in decomp
                    ),
                    "mean_queries": sum(r["query_count"] for r in decomp) / expected,
                    "target_unit": "parent support sets; no invented generated-child annotation mapping",
                },
            )
    for m in ALIASES:
        for c in ["A2", "A3", "A4"]:
            write_json(
                S / f"results/metrics/paired_A1_vs_{c}_{m}.json",
                paired(rows(f"D1_A1_{m}_dev"), rows(f"D1_{c}_{m}_dev")),
            )
    for n, m in metrics.items():
        write_json(S / f"results/metrics/{n}.json", m)
    write_json(S / "results/metrics/classification_summary.json", metrics)
    import csv

    with (S / "results/tables/classification.csv").open("w") as f:
        cols = [
            "experiment",
            "n",
            "accuracy",
            "macro_f1",
            "invalid_predictions",
            "instruction_noncompliance",
            "model_calls",
            "input_tokens",
            "output_tokens",
            "model_calls_per_parent",
            "input_tokens_per_parent",
            "output_tokens_per_parent",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for n, m in metrics.items():
            w.writerow({"experiment": n, **{k: m[k] for k in cols[1:]}})
    with (S / "results/tables/per_class.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "label", "precision", "recall", "f1", "support"])
        for n, m in metrics.items():
            for l, v in m["per_class"].items():
                w.writerow(
                    [n, l, v["precision"], v["recall"], v["f1-score"], v["support"]]
                )
    print(
        "Selected common prompt",
        condition,
        "best individual",
        best,
        "Dev mean scores",
        means,
        flush=True,
    )


if __name__ == "__main__":
    main()
