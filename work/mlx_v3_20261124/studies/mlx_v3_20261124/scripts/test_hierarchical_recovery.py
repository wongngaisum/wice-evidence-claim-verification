#!/usr/bin/env python3
"""Unit tests for hierarchical child cache, retry, reassembly, canonical guards."""

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

STUDY = Path(__file__).resolve().parents[1]
R = STUDY.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(STUDY / "src"))

from src.wice_aggregate import wice_aggregate
from hierarchical_assemble import reassemble_parent
from hierarchical_cache import (
    child_cache_key,
    child_succeeded,
    load_child_cache,
    save_child_cache,
)
from openrouter_client import (
    OpenRouterClient,
    is_transient_parse_failure,
    is_transient_truncation_failure,
)


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat_json_hierarchical(self, prompt, schema, schema_name="child_verdict"):
        self.calls += 1
        return self.responses.pop(0)


def test_wice_aggregation():
    assert wice_aggregate(["supported", "supported"]) == "supported"
    assert wice_aggregate(["not_supported", "supported"]) == "partially_supported"


def test_reassemble_partial():
    pred, reason = reassemble_parent(
        [{"child_id": "a", "prediction": "supported"}, {"child_id": "b", "prediction": None}]
    )
    assert pred is None
    assert reason and reason.startswith("incomplete_child_predictions")


def test_reassemble_full():
    pred, reason = reassemble_parent(
        [{"child_id": "a", "prediction": "supported"}, {"child_id": "b", "prediction": "not_supported"}]
    )
    assert pred == "partially_supported"
    assert reason is None


def test_cache_success_no_overwrite():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        h = child_cache_key("exp", "H1", "m", "p1", "p1-0")
        save_child_cache(
            d,
            h,
            {
                "success": True,
                "prediction": "supported",
                "attempts": [{"phase": "initial"}],
            },
        )
        save_child_cache(
            d,
            h,
            {"success": False, "prediction": None, "attempts": [{"phase": "retry"}]},
        )
        entry = load_child_cache(d, h)
        assert entry["prediction"] == "supported"
        assert entry.get("note") == "preserved_successful_prediction"


def test_cache_hit_skips_api(monkeypatch=None):
    from hierarchical_child_verify import verify_child_cached

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        client = FakeClient(
            [{"parsed": {"label": "supported", "evidence_ids": [], "rationale": "x"}, "usage": {}}]
        )
        r1 = verify_child_cached(
            client=client,
            experiment_id="exp",
            condition="H1",
            model="m",
            parent_id="p1",
            unit={"child_id": "p1-0", "text": "claim"},
            evidence=[(1, "ev")],
            prompt="prompt",
            schema={
                "type": "object",
                "required": ["label", "evidence_ids", "rationale"],
                "properties": {
                    "label": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "integer"}},
                    "rationale": {"type": "string"},
                },
            },
            cache_dir=d,
            gold_label_eval_only="supported",
            evidence_ids=[1],
        )
        assert client.calls == 1
        assert child_succeeded(r1)
        r2 = verify_child_cached(
            client=client,
            experiment_id="exp",
            condition="H1",
            model="m",
            parent_id="p1",
            unit={"child_id": "p1-0", "text": "claim"},
            evidence=[(1, "ev")],
            prompt="prompt",
            schema=r1  # wrong but unused
            if False
            else {
                "type": "object",
                "required": ["label", "evidence_ids", "rationale"],
                "properties": {
                    "label": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "integer"}},
                    "rationale": {"type": "string"},
                },
            },
            cache_dir=d,
            gold_label_eval_only="supported",
            evidence_ids=[1],
        )
        assert client.calls == 1
        assert r2.get("reused_from_cache")


def test_truncation_detection_and_retry():
    trunc = {
        "parsed": None,
        "validation_error": "empty message content (finish_reason=length, reasoning_tokens=2048)",
        "finish_reason": "error",
    }
    assert is_transient_truncation_failure(trunc)
    ok = {
        "parsed": {"label": "supported", "evidence_ids": [], "rationale": "ok"},
        "validation_error": None,
    }
    assert not is_transient_truncation_failure(ok)


def test_openrouter_hierarchical_retry_path():
    client = OpenRouterClient.__new__(OpenRouterClient)
    client.model_id = "deepseek/deepseek-v4.1-flash"
    client.generation = {
        "temperature": 0.0,
        "hierarchical_deepseek": {
            "initial_max_tokens": 16384,
            "truncation_retry_max_tokens": 32768,
        },
    }
    bodies = []

    def fake_one(messages, schema, schema_name, max_tokens, reasoning_effort=None):
        bodies.append({"max_tokens": max_tokens, "reasoning_effort": reasoning_effort})
        if len(bodies) == 1:
            return {
                "parsed": None,
                "validation_error": "empty message content (finish_reason=length, reasoning_tokens=2048)",
                "finish_reason": "error",
                "request_max_tokens": max_tokens,
            }
        return {
            "parsed": {"label": "supported", "evidence_ids": [], "rationale": "ok"},
            "finish_reason": "stop",
            "request_max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "usage": {"completion_tokens": 120, "prompt_tokens": 50},
        }

    client._one_chat_json = fake_one
    out = client.chat_json_hierarchical("hi", {"type": "object"}, "child_verdict")
    assert out["parsed"]["label"] == "supported"
    assert bodies[0]["max_tokens"] == 16384
    assert bodies[1]["max_tokens"] == 32768
    assert bodies[0]["reasoning_effort"] is None
    assert bodies[1]["reasoning_effort"] is None
    assert out["attempt_count"] == 2


def test_openrouter_parent_parse_retry():
    parse_err = {
        "parsed": None,
        "validation_error": "Expecting ',' delimiter: line 1 column 69 (char 68)",
        "finish_reason": "error",
    }
    assert is_transient_parse_failure(parse_err)
    client = OpenRouterClient.__new__(OpenRouterClient)
    client.model_id = "deepseek/deepseek-v4.1-flash"
    client.generation = {
        "parent_deepseek": {
            "initial_max_tokens": 16384,
            "truncation_retry_max_tokens": 32768,
            "parse_retries": 2,
        },
    }
    calls = []

    def fake_one(messages, schema, schema_name, max_tokens, reasoning_effort=None):
        calls.append(max_tokens)
        if len(calls) < 2:
            return dict(parse_err, request_max_tokens=max_tokens)
        return {
            "parsed": {"label": "partially_supported", "evidence_ids": [], "rationale": "ok"},
            "finish_reason": "stop",
            "request_max_tokens": max_tokens,
        }

    client._one_chat_json = fake_one
    out = client.chat_json_parent("hi", {"type": "object"}, "parent_verdict")
    assert out["parsed"]["label"] == "partially_supported"
    assert len(calls) == 2
    assert out["attempt_count"] == 2


def test_canonical_single_record():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "canon.jsonl"
        records = {"a": {"parent_id": "a", "v": 1}, "b": {"parent_id": "b", "v": 2}}
        with path.open("w") as f:
            for pid in sorted(records):
                f.write(json.dumps(records[pid]) + "\n")
        loaded = {json.loads(l)["parent_id"]: json.loads(l) for l in path.read_text().splitlines()}
        records["a"] = {"parent_id": "a", "v": 99}
        with path.open("w") as f:
            for pid in sorted(records):
                f.write(json.dumps(records[pid]) + "\n")
        loaded2 = [json.loads(l) for l in path.read_text().splitlines()]
        assert len(loaded2) == 2
        assert loaded2[0]["parent_id"] == "a"
        assert loaded2[0]["v"] == 99


if __name__ == "__main__":
    test_wice_aggregation()
    test_reassemble_partial()
    test_reassemble_full()
    test_cache_success_no_overwrite()
    test_cache_hit_skips_api()
    test_truncation_detection_and_retry()
    test_openrouter_hierarchical_retry_path()
    test_openrouter_parent_parse_retry()
    test_canonical_single_record()
    print("test_hierarchical_recovery: OK")