"""Child-level cache for hierarchical H1/H2 runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import digest, write_json


def child_cache_key(
    experiment_id: str,
    condition: str,
    model: str,
    parent_id: str,
    child_id: str,
) -> str:
    return digest(
        {
            "experiment_id": experiment_id,
            "condition": condition,
            "model": model,
            "parent_id": parent_id,
            "child_id": child_id,
        }
    )


def cache_path(cache_dir: Path, key_hash: str) -> Path:
    return cache_dir / f"{key_hash}.json"


def load_child_cache(cache_dir: Path, key_hash: str) -> dict | None:
    path = cache_path(cache_dir, key_hash)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def child_succeeded(entry: dict | None) -> bool:
    if not entry:
        return False
    return bool(entry.get("success")) and entry.get("prediction") in (
        "supported",
        "partially_supported",
        "not_supported",
    )


def save_child_cache(cache_dir: Path, key_hash: str, entry: dict) -> None:
    """Write cache entry; never downgrade a successful prediction."""
    path = cache_path(cache_dir, key_hash)
    prior = load_child_cache(cache_dir, key_hash)
    if child_succeeded(prior):
        incoming_ok = child_succeeded(entry)
        if not incoming_ok:
            entry = {
                **prior,
                "note": "preserved_successful_prediction",
                "rejected_overwrite_attempts": entry.get("attempts", []),
            }
        else:
            return
    write_json(path, entry)


def append_child_attempt(entry: dict, attempt_record: dict) -> dict:
    attempts = list(entry.get("attempts") or [])
    attempts.append(attempt_record)
    entry["attempts"] = attempts
    entry["attempt_count"] = len(attempts)
    return entry