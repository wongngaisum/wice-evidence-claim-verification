import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.metrics import f1_score

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S / "src"))
from backend import parse_output, adherence

spec = importlib.util.spec_from_file_location("analysis", S / "scripts/05_analyze.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
SCHEMA = json.loads((S / "configs/output_schema.json").read_text())


def record(label, gold="supported", parent="p"):
    return {
        "parent_id": parent,
        "example_id": parent,
        "gold_label": gold,
        "prediction": label,
        "split": "dev",
        "model_calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_keys": [parent],
    }


def test_unknown_label_rejected():
    with pytest.raises(Exception):
        parse_output(
            json.dumps(
                {"verdict": "refuted", "evidence_ids": [], "audit": [], "rationale": ""}
            ),
            SCHEMA,
            [],
            "A1",
        )


def test_illegal_evidence_id_rejected():
    with pytest.raises(ValueError):
        parse_output(
            json.dumps(
                {
                    "verdict": "supported",
                    "evidence_ids": [9],
                    "audit": [],
                    "rationale": "",
                }
            ),
            SCHEMA,
            [1],
            "A1",
        )


def test_adherence_does_not_change_valid_label():
    x = {
        "verdict": "supported",
        "evidence_ids": [1],
        "audit": [
            {"component": "valid component", "status": "supported", "evidence_ids": [1]}
        ],
        "rationale": "",
    }
    assert parse_output(json.dumps(x), SCHEMA, [1], "A1")["verdict"] == "supported"
    assert adherence(x, "A1") == ["unrequested audit"]


def test_plurality_tie_and_costs():
    members = {
        m: [record(l)]
        for m, l in zip(
            a.ALIASES,
            [
                "supported",
                "supported",
                "not_supported",
                "not_supported",
                "partially_supported",
            ],
        )
    }
    r = a.elect(members)[0]
    assert r["prediction"] == "not_supported" and r["tied"]
    assert (
        r["model_calls"] == 5
        and r["voting_llm_calls"] == 0
        and r["new_model_calls"] == 0
    )


def test_invalid_vote_not_silently_removed():
    members = {m: [record("supported")] for m in a.ALIASES}
    members["gemma"] = [record(None)]
    assert a.elect(members)[0]["prediction"] is None


def test_fast_parent_bootstrap_metric_matches_sklearn():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 3, 1, 0, 2, 1])
    assert (
        abs(
            a.fast_f1(y, p)
            - f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
        )
        < 1e-12
    )


def test_child_pseudoreplication_rejected():
    with pytest.raises(AssertionError):
        a.metric([record("supported"), record("supported")])


def test_confirmation_and_demonstrations_disjoint():
    x = json.loads((S / "data/split_manifest.json").read_text())
    h = set(x["confirmation_ids"])
    assert (
        len(h) == 200
        and h.isdisjoint(x["smoke_ids"])
        and h.isdisjoint(x["excluded_from_confirmation"])
    )
    assert {"train04588", "train41647", "train17534"} <= set(
        x["excluded_from_confirmation"]
    )


def test_parent_paired_transition_denominator():
    b = [record("supported", parent="a"), record("not_supported", parent="b")]
    p = [record("not_supported", parent="a"), record("supported", parent="b")]
    r = a.paired(b, p, 20)
    assert (
        r["overcorrections"] == 1
        and r["successful_corrections"] == 1
        and r["baseline_correct"] == 1
        and r["overcorrection_rate"] == 1
    )


def test_paired_comparison_rejects_different_parent_cohorts():
    with pytest.raises(AssertionError):
        a.paired(
            [record("supported", parent="a")], [record("supported", parent="b")], 20
        )


def test_ensemble_rejects_inconsistent_gold_labels():
    members = {m: [record("supported")] for m in a.ALIASES}
    members["gemma"] = [record("supported", gold="not_supported")]
    with pytest.raises(AssertionError):
        a.elect(members)
