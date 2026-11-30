"""Ground-truth classification, paired uncertainty, correction and ensemble analysis."""

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from .common import LABELS


def classification(rows: list[dict]) -> dict:
    y = [r["gold_label"] for r in rows]
    pred = [r.get("prediction") or "__parse_failure__" for r in rows]
    return {
        "n": len(rows),
        "gold_class_coverage": sorted(set(y)),
        "observed_class_macro_f1": f1_score(
            y, pred, labels=sorted(set(y)), average="macro", zero_division=0
        ),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
        "per_class": classification_report(
            y, pred, labels=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": LABELS + ["__parse_failure__"],
        "confusion_matrix": confusion_matrix(
            y, pred, labels=LABELS + ["__parse_failure__"]
        ).tolist(),
        "parse_failures": sum(p == "__parse_failure__" for p in pred),
        "model_calls": sum(r.get("model_calls", 0) for r in rows),
        "input_tokens": sum(r.get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r.get("output_tokens", 0) for r in rows),
        "inference_seconds": sum(r.get("inference_seconds", 0) for r in rows),
        "invalid_citations": sum(bool(r.get("invalid_citations", [])) for r in rows),
    }


def paired(
    baseline: list[dict], proposed: list[dict], replicates: int = 2000, seed: int = 42
) -> dict:
    b = {r["example_id"]: r for r in baseline}
    p = {r["example_id"]: r for r in proposed}
    ids = sorted(b.keys() & p.keys())
    if not ids:
        raise ValueError("No common examples")
    y = np.array([b[i]["gold_label"] for i in ids])
    bp = np.array([b[i].get("prediction") or "__parse_failure__" for i in ids])
    pp = np.array([p[i].get("prediction") or "__parse_failure__" for i in ids])
    bc = bp == y
    pc = pp == y
    corrected = int((~bc & pc).sum())
    over = int((bc & ~pc).sum())
    rng = np.random.default_rng(seed)
    ad = []
    fd = []
    for _ in range(replicates):
        ind = rng.integers(0, len(ids), len(ids))
        ad.append(float(np.mean(pp[ind] == y[ind]) - np.mean(bp[ind] == y[ind])))
        fd.append(
            float(
                f1_score(
                    y[ind], pp[ind], labels=LABELS, average="macro", zero_division=0
                )
                - f1_score(
                    y[ind], bp[ind], labels=LABELS, average="macro", zero_division=0
                )
            )
        )
    return {
        "n": len(ids),
        "successful_corrections": corrected,
        "overcorrections": over,
        "baseline_correct": int(bc.sum()),
        "overcorrection_rate": over / int(bc.sum()) if bc.sum() else None,
        "accuracy_delta": float(pc.mean() - bc.mean()),
        "accuracy_delta_ci95": np.quantile(ad, [0.025, 0.975]).tolist(),
        "macro_f1_delta": float(
            f1_score(y, pp, labels=LABELS, average="macro", zero_division=0)
            - f1_score(y, bp, labels=LABELS, average="macro", zero_division=0)
        ),
        "macro_f1_delta_ci95": np.quantile(fd, [0.025, 0.975]).tolist(),
        "mcnemar_exact_p": float(binomtest(corrected, corrected + over, 0.5).pvalue)
        if corrected + over
        else 1.0,
        "correction_ids": [i for j, i in enumerate(ids) if not bc[j] and pc[j]],
        "overcorrection_ids": [i for j, i in enumerate(ids) if bc[j] and not pc[j]],
    }


def error_correlation(model_rows: dict[str, list[dict]]) -> dict:
    maps = {m: {r["example_id"]: r for r in rows} for m, rows in model_rows.items()}
    ids = sorted(set.intersection(*(set(x) for x in maps.values())))
    names = list(maps)
    if not ids:
        return {"n": 0}
    errors = {
        m: np.array(
            [maps[m][i].get("prediction") != maps[m][i]["gold_label"] for i in ids],
            dtype=float,
        )
        for m in names
    }
    cor = {}
    for j, m in enumerate(names):
        for n in names[j + 1 :]:
            cor[m + "/" + n] = (
                float(np.corrcoef(errors[m], errors[n])[0, 1])
                if errors[m].std() and errors[n].std()
                else None
            )
    return {
        "n": len(ids),
        "disagreement_rate": float(
            np.mean(
                [len({maps[m][i].get("prediction") for m in names}) > 1 for i in ids]
            )
        ),
        "pairwise_binary_error_correlation": cor,
    }
