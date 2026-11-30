#!/usr/bin/env python3
"""Matched H4 child and parent-judge ensembles, on the 223 gate-accepted parents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path

path = Path(__file__).with_name("13_run_j_series.py")
spec = importlib.util.spec_from_file_location("jseries", path)
j = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j)
from prompt_builder import child_prompt

DEEPSEEK = j.MODEL
MODELS = {"qwen": "qwen/qwen3.8-flash", "mistral": "mistralai/mistral-small-2603", "gpt": "openai/gpt-4.1-mini", "gemini": "google/gemini-2.5-flash"}
PROMPTS = {
    "coverage": "Before deciding, map each factual component of the parent to an assessed child. Identify any uncovered component in your concise rationale.",
    "scope": "Check temporal, causal and quantifier scope first. In your concise rationale identify which child assessment most affects the verdict."
}
TIE_ORDER = ("not_supported", "partially_supported", "supported")


def build_voted_children(parents, args):
    clients = {key: j.OpenRouterClient(model) for key, model in MODELS.items()}
    def verify(item):
        pid, row = item
        parent = j.PARENTS[pid]
        voted = []
        for child in row["children"]:
            ids = child["evidence_ids_presented"]
            evidence = [(i, parent["evidence"][i]) for i in ids]
            members = {"deepseek": child}
            for key, model in MODELS.items():
                entry = j.verify_child_cached(client=clients[key], experiment_id="J_child_vote_dev349",
                    condition="H4_per_child_top5", model=model, parent_id=pid, unit=child,
                    evidence=evidence, prompt=child_prompt(child["text"], evidence), schema=j.CHILD_SCHEMA,
                    cache_dir=j.S/"results/cache/hierarchical_children", gold_label_eval_only=parent["gold_label"],
                    evidence_ids=ids)
                members[key] = dict(prediction=entry["prediction"], raw_response=entry["final_response"],
                                    cache_key_hash=entry["cache_key_hash"])
            labels = [r["prediction"] for r in members.values()]
            valid = all(label in j.LABELS for label in labels)
            label = max(TIE_ORDER, key=labels.count) if valid else None
            reasons = []
            cited = set()
            for key, rec in members.items():
                parsed = (rec["raw_response"] or {}).get("parsed") or {}
                reasons.append(f"{key} ({rec['prediction']}): {parsed.get('rationale','')}")
                cited.update(parsed.get("evidence_ids", []))
            voted.append(dict(child_id=child["child_id"], text=child["text"], prediction=label,
                evidence_ids_presented=ids, member_assessments=members,
                raw_response={"parsed":{"rationale":"\n".join(reasons), "evidence_ids":sorted(cited)}}))
        return pid, dict(parent_id=pid, children=voted)
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pid,row in pool.map(verify, parents.items()):
            results[pid] = row
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--families", choices=list(MODELS), nargs="+", default=["qwen","mistral"])
    args = parser.parse_args()
    args.judge_evidence = "union_child_inputs"
    args.prompt_condition = "J5"
    for key in set(MODELS) - set(args.families):
        del MODELS[key]
    h4 = {p:r for p,r in j.load(j.canonical_path("H4")).items() if r.get("parent_prediction") in j.LABELS}
    if args.limit:
        h4 = dict(sorted(h4.items())[:args.limit])
    def judge(condition, model, parents, instruction=""):
        j.MODEL = model
        args.judge_instruction = instruction
        rows = j.run_condition(condition, parents, args, j.OpenRouterClient(model),
                               "h4_per_child_top5_labels_rationales", True, False)
        if args.limit and any(rows[p].get("parent_prediction") not in j.LABELS for p in parents):
            raise RuntimeError(f"{condition} smoke failed. Inspect saved response.")
    for key,model in MODELS.items():
        judge(f"J5_judge_{key}", model, h4)
    for key,instruction in PROMPTS.items():
        judge(f"J5_prompt_{key}", DEEPSEEK, h4, instruction)
    voted = build_voted_children(h4, args)
    for key in MODELS:
        constituent = {}
        for pid,row in voted.items():
            children = [dict(child, **child["member_assessments"][key]) for child in row["children"]]
            constituent[pid] = dict(row, children=children)
        judge(f"J5_child_{key}", DEEPSEEK, constituent)
    judge("J5_child_vote_"+"_".join(MODELS), DEEPSEEK, voted)


if __name__ == "__main__":
    main()
