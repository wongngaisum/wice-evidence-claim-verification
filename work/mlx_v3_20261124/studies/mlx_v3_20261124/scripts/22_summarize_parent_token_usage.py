#!/usr/bin/env python3
"""Per-parent prompt/completion token stats from parent_verify API caches (appendix table)."""

from __future__ import annotations

import argparse
import json
import statistics as stats
from pathlib import Path
from typing import Any

S = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = S / "results/cache/parent_verify"
DEFAULT_CONDITIONS = ("B0", "L1", "L2", "L3")
DEFAULT_SCOPE = "dev349"


def parent_token_totals(record: dict) -> tuple[int, int, int, int]:
    """Return (prompt, completion, reasoning, n_attempts) for one parent cache row."""
    prompt = completion = reasoning = 0
    log = record.get("parent_call_log") or []
    if log:
        calls = 0
        for attempt in log:
            response = attempt.get("response") or {}
            usage = response.get("usage") or attempt.get("usage") or {}
            prompt += int(usage.get("prompt_tokens") or 0)
            completion += int(usage.get("completion_tokens") or 0)
            details = usage.get("completion_tokens_details") or {}
            reasoning += int(details.get("reasoning_tokens") or 0)
            calls += 1
        return prompt, completion, reasoning, calls
    usage = (record.get("raw_response") or {}).get("usage") or {}
    prompt += int(usage.get("prompt_tokens") or 0)
    completion += int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    reasoning += int(details.get("reasoning_tokens") or 0)
    return prompt, completion, reasoning, 1


def summarize(values: list[int | float]) -> dict[str, float | int] | None:
    if not values:
        return None
    return {
        "n": len(values),
        "mean": stats.mean(values),
        "std": stats.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def collect(
    cache_dir: Path,
    scope: str,
    conditions: tuple[str, ...],
) -> dict[str, Any]:
    by_condition: dict[str, dict[str, list[int]]] = {}
    for path in sorted(cache_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        key = record.get("cache_key") or {}
        condition = key.get("condition")
        experiment_id = key.get("experiment_id") or ""
        if condition not in conditions or scope not in experiment_id:
            continue
        prompt, completion, reasoning, calls = parent_token_totals(record)
        bucket = by_condition.setdefault(
            condition,
            {"prompt": [], "completion": [], "reasoning": [], "total": [], "calls": []},
        )
        bucket["prompt"].append(prompt)
        bucket["completion"].append(completion)
        bucket["reasoning"].append(reasoning)
        bucket["total"].append(prompt + completion)
        bucket["calls"].append(calls)

    out: dict[str, Any] = {
        "scope": scope,
        "cache_dir": str(cache_dir),
        "conditions": list(conditions),
        "per_condition": {},
    }
    for condition in conditions:
        rows = by_condition.get(condition)
        if not rows:
            out["per_condition"][condition] = {"status": "missing", "n_parents": 0}
            continue
        out["per_condition"][condition] = {
            "status": "ok",
            "n_parents": len(rows["total"]),
            "prompt_tokens": summarize(rows["prompt"]),
            "completion_tokens": summarize(rows["completion"]),
            "reasoning_tokens": summarize(rows["reasoning"]),
            "total_tokens": summarize(rows["total"]),
            "api_calls": summarize(rows["calls"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE,
        help="Directory of parent_verify cache JSON files",
    )
    parser.add_argument(
        "--scope",
        default=DEFAULT_SCOPE,
        help="Substring matched against cache_key.experiment_id (default: dev349)",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(DEFAULT_CONDITIONS),
        help="Condition codes to include (default: B0 L1 L2 L3)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=S / "results/metrics/parent_verify_token_usage.json",
        help="JSON summary path",
    )
    args = parser.parse_args()
    if not args.cache_dir.is_dir():
        raise SystemExit(f"cache directory not found: {args.cache_dir}")

    report = collect(args.cache_dir, args.scope, tuple(args.conditions))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()