"""LLM decomposition cache (C1/C2, D2-H, H4/H5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import digest, write_json


def decomposition_cache_key(
    experiment_id: str, decomposition_mode: str, model: str, parent_id: str
) -> str:
    return digest(
        {
            "experiment_id": experiment_id,
            "decomposition_mode": decomposition_mode,
            "model": model,
            "parent_id": parent_id,
        }
    )


def cache_path(cache_dir: Path, key_hash: str) -> Path:
    return cache_dir / f"{key_hash}.json"


def load_decomposition(cache_dir: Path, key_hash: str) -> dict | None:
    path = cache_path(cache_dir, key_hash)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_decomposition(cache_dir: Path, key_hash: str, entry: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json(cache_path(cache_dir, key_hash), entry)


def decomposition_succeeded(entry: dict) -> bool:
    subs = (entry.get("parsed") or {}).get("subclaims") or []
    return bool(entry.get("success") and subs)