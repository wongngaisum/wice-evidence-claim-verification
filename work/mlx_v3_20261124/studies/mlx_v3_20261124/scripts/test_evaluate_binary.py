#!/usr/bin/env python3
"""Tests for binary WiCE collapse and missing-prediction handling."""

import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from binary_eval import (
    WICE_TO_BINARY,
    evaluate_condition,
    valid_eval_rows,
    wice_to_binary,
)


def test_wice_to_binary_mapping():
    assert WICE_TO_BINARY["supported"] == "supported"
    assert WICE_TO_BINARY["partially_supported"] == "not_supported"
    assert WICE_TO_BINARY["not_supported"] == "not_supported"
    assert wice_to_binary("partially_supported") == "not_supported"
    assert wice_to_binary("supported") == "supported"
    assert wice_to_binary(None) is None


def test_missing_predictions_excluded():
    rows = [
        {
            "parent_id": "a",
            "gold_label_wice": "supported",
            "prediction_wice": "supported",
        },
        {
            "parent_id": "b",
            "gold_label_wice": "not_supported",
            "prediction_wice": None,
        },
        {
            "parent_id": "c",
            "gold_label_wice": "partially_supported",
            "prediction_wice": "not_supported",
        },
    ]
    valid, stats = valid_eval_rows(rows)
    assert len(valid) == 2
    assert stats["excluded_missing_prediction"] == 1
    assert stats["valid"] == 2
    assert {r["parent_id"] for r in valid} == {"a", "c"}


def test_binary_classification_f1_fields():
    rows = [
        {
            "parent_id": "dev00001",
            "gold_label_wice": "supported",
            "prediction_wice": "supported",
        },
    ]
    report = evaluate_condition(rows, "T", "mem")
    bc = report["binary_classification"]
    assert bc["f1"] == bc["macro_f1"]
    assert bc["precision"] is not None
    assert bc["recall"] is not None
    assert isinstance(bc["f1"], float)


def test_same_parent_ids_three_class_and_binary():
    rows = [
        {
            "parent_id": "dev00001",
            "gold_label_wice": "partially_supported",
            "prediction_wice": "supported",
        },
        {
            "parent_id": "dev00002",
            "gold_label_wice": "not_supported",
            "prediction_wice": "not_supported",
        },
    ]
    report = evaluate_condition(rows, "T", "mem")
    assert report["three_class"]["n_evaluated"] == report["binary"]["n_evaluated"] == 2
    assert report["parent_ids_evaluated"] == ["dev00001", "dev00002"]
    assert report["binary"]["per_class"][0]["label"] == "supported"
    assert report["binary"]["per_class"][1]["label"] == "not_supported"
    # dev00001: gold PS→NS, pred S→S; one binary mismatch
    assert report["binary"]["accuracy"] == 0.5


def test_never_impute_null_as_class():
    rows = [
        {"parent_id": "x", "gold_label_wice": "supported", "prediction_wice": None},
    ]
    report = evaluate_condition(rows, "T", "mem")
    assert report["coverage"]["valid"] == 0
    assert report["three_class"]["n_evaluated"] == 0
    assert report["binary"]["n_evaluated"] == 0


if __name__ == "__main__":
    test_wice_to_binary_mapping()
    test_binary_classification_f1_fields()
    test_missing_predictions_excluded()
    test_same_parent_ids_three_class_and_binary()
    test_never_impute_null_as_class()
    print("test_evaluate_binary: ok")