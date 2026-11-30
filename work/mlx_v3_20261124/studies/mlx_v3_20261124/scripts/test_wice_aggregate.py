#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.wice_aggregate import AGGREGATION_EXAMPLES, wice_aggregate, wice_parent_aggregate


def test_table():
    for children, expected in AGGREGATION_EXAMPLES.items():
        assert wice_aggregate(list(children)) == expected


def test_single_child():
    assert wice_aggregate(["supported"]) == "supported"
    assert wice_aggregate(["not_supported"]) == "not_supported"
    assert wice_aggregate(["partially_supported"]) == "partially_supported"


def test_duplicates():
    assert wice_aggregate(["supported", "supported", "supported"]) == "supported"
    assert wice_aggregate(["not_supported", "not_supported"]) == "not_supported"
    assert wice_aggregate(["supported", "supported", "not_supported"]) == "partially_supported"


def test_mixed():
    assert (
        wice_aggregate(["supported", "partially_supported", "not_supported"])
        == "partially_supported"
    )


def test_invalid():
    for fn in (wice_aggregate, wice_parent_aggregate):
        try:
            fn([])
            raise AssertionError("expected ValueError for empty list")
        except ValueError:
            pass
        try:
            fn(["supported", "bogus"])
            raise AssertionError("expected ValueError for invalid label")
        except ValueError:
            pass


if __name__ == "__main__":
    test_table()
    test_single_child()
    test_duplicates()
    test_mixed()
    test_invalid()
    print("wice_aggregate: OK")