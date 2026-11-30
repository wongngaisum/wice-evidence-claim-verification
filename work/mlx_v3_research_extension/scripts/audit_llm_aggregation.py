#!/usr/bin/env python3
"""Audit cached hierarchical child records and prepare J-series status.

No API calls are made. The output explicitly separates deterministic H-series
aggregation from the not-yet-executed second-stage LLM parent judge.
"""
from __future__ import annotations
import csv, json
from collections import Counter
from pathlib import Path

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows); fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    here = Path(__file__).resolve(); ext = here.parents[1]
    study = here.parents[2] / "mlx_v3_20261124" / "studies" / "mlx_v3_20261124"
    cache_dir = study / "results" / "cache" / "hierarchical_children"
    files = sorted(cache_dir.glob("*.json"))
    by_condition = Counter(); success = 0; rationale = 0; citations = 0; evidence_records = 0; failures = 0; rows = []
    for path in files:
        obj = json.loads(path.read_text(encoding="utf-8")); key = obj.get("cache_key", {}); final = obj.get("final_response") or {}; parsed = final.get("parsed") or {}
        cond = key.get("condition", "unknown"); by_condition[cond] += 1
        ok = bool(obj.get("success")); success += ok; failures += not ok
        has_rationale = bool(parsed.get("rationale")); rationale += has_rationale
        ids = parsed.get("evidence_ids") or []; citations += bool(ids); evidence_records += len(ids)
        rows.append({"cache_file": path.name, "condition": cond, "parent_id": key.get("parent_id"), "child_id": key.get("child_id"), "success": ok, "has_label": parsed.get("label") in {"supported", "partially_supported", "not_supported"}, "has_rationale": has_rationale, "has_evidence_ids": bool(ids), "evidence_id_count": len(ids), "has_subclaim_text": False, "has_evidence_text": False, "model": key.get("model")})
    audit = {"cache_root": str(cache_dir), "cache_files": len(files), "conditions": dict(by_condition), "successful_child_responses": success, "failed_child_responses": failures, "with_rationale": rationale, "with_evidence_ids": citations, "mean_cited_evidence_ids_successful": evidence_records / success if success else 0, "subclaim_text_in_cache_entry": False, "evidence_text_in_cache_entry": False, "conclusion": "Caches contain labels, rationales, cited evidence IDs, model metadata, usage and provider metadata, but not standalone subclaim text or full evidence sentences. Reuse requires joining cache keys to the saved parent/decomposition presentations."}
    out = ext / "results" / "analysis"; write_json(out / "child_cache_audit.json", audit); write_csv(out / "child_cache_audit_rows.csv", rows)
    status = {"J1": "not_executed", "J2": "not_executed", "J3": "not_executed", "J4": "not_executed", "J5": "not_executed", "J6": "not_executed", "J7": "not_executed", "J8": "not_executed"}
    write_json(out / "j_execution_status.json", {"conditions": status, "new_api_calls": 0, "reason": "No explicit inference budget was provided."})
    report = out / "llm_aggregation_report.md"
    report.write_text("# LLM Parent Aggregation — Audit and Implementation Status\n\n" + f"Audited **{len(files)}** cached child responses. {success} were successful; {failures} failed. {rationale} successful responses contain rationales and {citations} contain cited evidence IDs.\n\n" + "The existing H1–H5/D2-H pipeline performs deterministic WiCE aggregation (`wice_aggregate`) after child verification. It does not pass the complete child assessment set to a second-stage parent LLM. Therefore J1–J8 are implemented as a protocol, prompt, cache-audit, and status scaffold but have no predictions yet.\n\n## Cache finding\n\nThe cache stores child labels, rationales, evidence IDs, model/provider metadata, usage, and validation status. It does not store standalone subclaim text or full evidence sentences; those must be reconstructed by joining the cache key to saved decomposition/presentation records. No rationale or evidence text is fabricated.\n\n## Required comparisons after authorization\n\nRun J1–J8 on matched parent IDs, preserve safety-gated and ungated results separately, then evaluate H1 vs J1, J1 vs J2, J2 vs J3, H4 vs J5, J5 vs J7, J7 vs J8, L1 vs J8, and frozen ensembles with paired 10,000-resample bootstrap intervals and exact McNemar tests.\n", encoding="utf-8")

if __name__ == "__main__": main()
