"""Pilot vs full Dev scope helpers."""

from __future__ import annotations

import json
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]


def scope_tags(full_dev: bool) -> tuple[str, str]:
    suffix = "dev349" if full_dev else "pilot_v25"
    return suffix, suffix


def experiment_suffix(full_dev: bool) -> str:
    return "dev349" if full_dev else "pilot_v25"


def load_parent_ids(full_dev: bool, manifest: str = "data/pilot_parent_ids_v25.json") -> list[str]:
    if full_dev:
        gold = json.loads((STUDY / "data/gold_children_dev.json").read_text())
        return sorted(gold.keys())
    data = json.loads((STUDY / manifest).read_text())
    return data["parent_ids"]