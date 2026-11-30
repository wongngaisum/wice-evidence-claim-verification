#!/usr/bin/env python3
"""Run reasoning-aware second-stage parent aggregation (J1--J8).

The runner is cache-first and resumable. J1--J3 reuse H1 gold-child records;
J4--J6 reuse accepted H4 LLM-child records. J7/J8 add child verification for
H4 safety-gate rejects using cached C1 decompositions and shared parent Top-5
evidence, and mark this evidence policy explicitly in every record.
"""
from __future__ import annotations
import argparse, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R)); sys.path.insert(0, str(S / "src"))
from openrouter_client import OpenRouterClient
from src.common import digest
from parent_verify import verify_parent_cached
from parent_verify_cache import parent_cache_key, save_cache, load_cache, parent_succeeded
from structured_validate import validate_child_response
from prompt_builder import format_evidence, WICE_DEFINITIONS
from hierarchical_child_verify import verify_child_cached

MODEL = "deepseek/deepseek-v4.1-flash"
LABELS = {"supported", "partially_supported", "not_supported"}
SCHEMA = json.loads((S / "configs/schemas/parent_verdict.json").read_text())
CHILD_SCHEMA = json.loads((S / "configs/schemas/child_verdict.json").read_text())
PARENTS = {r["parent_id"]: r for r in (json.loads(x) for x in (S / "data/parents_dev.jsonl").read_text().splitlines() if x.strip())}

def load(path):
    if not path.exists(): return {}
    return {r["parent_id"]: r for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())}

def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows)), encoding="utf-8")
    tmp.replace(path)

def child_records(row):
    return row.get("children") or []

def judge_prompt(condition, parent, children, include_rationale, include_evidence):
    lines = [WICE_DEFINITIONS, "You are the second-stage parent judge. Do not blindly vote child labels. Inspect whether the decomposition preserves all original factual components, scope, temporal/causal relations, and whether evidence-grounded rationales justify the child labels. Missing evidence is not automatically contradiction. Return one parent label.", f"J_CONDITION: {condition}", f"PARENT CLAIM: {parent['claim']}", "CHILD ASSESSMENTS:"]
    for c in children:
        parsed = (c.get("raw_response") or {}).get("parsed") or {}
        text = [f"CHILD_ID: {c.get('child_id')}", f"SUBCLAIM: {c.get('text','')}", f"CHILD_LABEL: {c.get('prediction')}"]
        if include_rationale: text.append(f"CHILD_RATIONALE: {parsed.get('rationale','')}")
        if include_evidence:
            ids = c.get("evidence_ids_presented") or []
            text.append("CHILD_EVIDENCE:\n" + format_evidence([(i, parent["evidence"][i]) for i in ids if i < len(parent.get("evidence", []))]))
        lines.append("\n".join(text))
    lines.append("OUTPUT REQUIREMENT: JSON with label, evidence_ids, rationale. Cite only integer evidence IDs shown above.")
    return "\n\n".join(lines)

def canonical_path(condition): return S / "results/raw" / f"{condition}_openrouter_dev349_canonical.jsonl"

def make_record(condition, pid, parent, children, resp, input_policy):
    parsed = resp.get("parsed") or {}; cited = parsed.get("evidence_ids") or []
    valid = parsed.get("label") in LABELS and all(isinstance(i, int) and 0 <= i < len(parent.get("evidence", [])) for i in cited)
    return {"experiment_id": f"{condition}_openrouter_dev349", "parent_id": pid, "gold_label_eval_only": parent["gold_label"], "parent_prediction": parsed.get("label") if valid else None, "condition": condition, "model": MODEL, "aggregation": "llm_parent_judge", "input_policy": input_policy, "children": children, "parent_judge_response": resp, "validation_error": None if valid else "invalid_label_or_evidence_citation", "timestamp": time.time()}

def run_condition(condition, base_rows, args, client, input_policy, include_rationale, include_evidence):
    base_condition = getattr(args, "prompt_condition", condition)
    policy = getattr(args, "judge_evidence", "union_child_inputs")
    external_evidence = include_evidence and policy != "union_child_inputs"
    evidence_rows = {}
    if external_evidence:
        condition = f"{condition}_{policy}"
        input_policy += f"_{policy}"
        if policy in ("L1", "L3"):
            evidence_rows = load(canonical_path(policy))
    path = canonical_path(condition); done = load(path); ids = sorted(base_rows)
    if args.limit: ids = ids[:args.limit]
    cache_dir = S / "results/cache/parent_verify"
    experiment = f"{condition}_openrouter_dev349"
    def evidence_ids(children, pid):
        if external_evidence:
            if policy == "union_child_inputs_flat":
                return list(dict.fromkeys(i for c in children for i in c["evidence_ids_presented"]))
            if policy == "union_child_citations":
                return sorted({i for c in children for i in
                    ((c.get("raw_response") or {}).get("parsed") or {}).get("evidence_ids", [])
                    if i in c["evidence_ids_presented"]})
            if policy == "parent_top5":
                return list(PARENTS[pid]["evidence_ids"])
            return evidence_rows[pid]["evidence_ids_presented"]
        if include_evidence:
            return sorted({i for c in children for i in c["evidence_ids_presented"]})
        visible = set()
        if include_rationale:
            for child in children:
                parsed = (child.get("raw_response") or {}).get("parsed") or {}
                references = re.findall(r"\[([0-9,; ]+)\]", parsed.get("rationale") or "")
                references += re.findall(
                    r"\b(?:evidence|sentences?|sources?|IDs?)\s*#?\s*(\d+(?:(?:,\s*|\s+and\s+)\d+)*)",
                    parsed.get("rationale") or "", re.I)
                references += re.findall(r"\b(\d+)\s+(?:confirms|states|says|shows|mentions|supports)\b",
                                         parsed.get("rationale") or "", re.I)
                mentioned = {int(n) for group in references for n in re.findall(r"\d+", group)}
                literal_ids = {int(n) for n in re.findall(r"\b\d+\b", parsed.get("rationale") or "")}
                mentioned.update(literal_ids.intersection(parsed.get("evidence_ids") or []))
                visible.update(mentioned.intersection(child["evidence_ids_presented"]))
        return sorted(visible)

    if external_evidence:
        # All appendix variants use the base condition in the actual prompt.
        # Equal ordered evidence and child records yield identical requests.
        for other_policy in ("union_child_inputs_flat", "union_child_citations", "parent_top5", "L3", "L1"):
            if other_policy == policy:
                continue
            other_name = f"{base_condition}_{other_policy}"
            for pid, prior in load(canonical_path(other_name)).items():
                if pid not in base_rows or pid not in ids or done.get(pid, {}).get("parent_prediction") in LABELS:
                    continue
                children = child_records(base_rows[pid])
                if (prior.get("parent_prediction") in LABELS and prior.get("model") == MODEL
                        and prior.get("evidence_ids_presented") == evidence_ids(children, pid)
                        and children == prior.get("children")):
                    done[pid] = dict(prior, condition=condition, experiment_id=experiment,
                                     input_policy=input_policy, reused_from_condition=other_name,
                                     source_cache_key_hash=prior.get("cache_key_hash"))
        if done:
            dump(path, done)
    # Import surviving canonical successes before scheduling any paid requests.
    for pid in ids:
        record = done.get(pid, {})
        if not record:
            continue
        response = record.get("parent_judge_response") or record.get("raw_response") or {}
        allowed = evidence_ids(child_records(base_rows[pid]), pid)
        validation = validate_child_response(response.get("parsed"), SCHEMA, set(allowed))
        if validation["semantic_ok"] and record.get("parent_prediction") is None:
            record.update(parent_prediction=response["parsed"]["label"], validation_error=None,
                          evidence_ids_presented=allowed, revalidated_from_saved_response=True)
            dump(path, done)
        if validation["semantic_ok"] and response["parsed"]["label"] == record.get("parent_prediction"):
            key = parent_cache_key(experiment, condition, MODEL, pid)
            previous = load_cache(cache_dir, key) or {}
            if not parent_succeeded(previous):
                save_cache(cache_dir, key, dict(previous, cache_key_hash=key, cache_key=dict(
                    experiment_id=experiment, condition=condition, model=MODEL, parent_id=pid),
                    prediction=record["parent_prediction"], success=True, raw_response=response,
                    validation=validation, evidence_ids_presented=allowed))
    pending = [pid for pid in ids if not (pid in done and done[pid].get("parent_prediction") in LABELS)]
    if getattr(args, "cache_only", False):
        pending = [pid for pid in pending if parent_succeeded(load_cache(cache_dir,
            parent_cache_key(experiment, condition, MODEL, pid)) or {})]
    def one(pid):
        parent = PARENTS[pid]; children = child_records(base_rows[pid])
        if not children or any(c.get("prediction") not in LABELS for c in children):
            return pid, dict(parent_id=pid, condition=condition, gold_label_eval_only=parent["gold_label"],
                             parent_prediction=None, validation_error="incomplete_child_assessments")
        prompt = judge_prompt(base_condition, parent, children, include_rationale,
                              include_evidence and not external_evidence)
        if getattr(args, "judge_instruction", ""):
            prompt += "\n" + args.judge_instruction
        if external_evidence:
            supplied = [(i, parent["evidence"][i]) for i in evidence_ids(children, pid)]
            prompt += "\nPARENT EVIDENCE:\n" + format_evidence(supplied)
        # Preserve the v3 parent protocol: 16k initial budget with 32k
        # truncation/parse recovery for DeepSeek reasoning plus JSON output.
        allowed = evidence_ids(children, pid)
        entry = verify_parent_cached(client=client, experiment_id=experiment,
            condition=condition, model=MODEL, parent_id=pid, prompt=prompt,
            schema=SCHEMA, cache_dir=cache_dir, evidence_ids=allowed)
        record = make_record(condition, pid, parent, children, entry["raw_response"], input_policy)
        record.update(run_hash=digest({"condition": condition, "model": MODEL, "input_policy": input_policy, "suffix": "dev349"}),
            parent_prediction=entry.get("prediction"), raw_response=entry["raw_response"],
            cache_key_hash=entry["cache_key_hash"], reused_from_cache=bool(entry.get("reused_from_cache")),
            validation_error=entry.get("validation", {}).get("errors") or None,
            evidence_ids_presented=allowed)
        return pid, record
    completed = len(ids) - len(pending)
    queue = iter(pending)
    fatal = None
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {pool.submit(one, pid) for _, pid in zip(range(args.workers), queue)}
        while active:
            future = next(as_completed(active))
            active.remove(future)
            pid, record = future.result()
            done[pid] = record
            completed += 1
            dump(path, done)
            error = (record.get("raw_response") or {}).get("validation_error") or ""
            if error.startswith(("HTTP 401", "HTTP 402", "HTTP 403")):
                fatal = error
            if completed % 10 == 0 or completed == len(ids):
                print(condition, completed, "/", len(ids), flush=True)
            if not fatal and (pid := next(queue, None)) is not None:
                active.add(pool.submit(one, pid))
    if fatal:
        raise RuntimeError(f"{condition} paused with completed requests checkpointed: {fatal}")
    return done

def reuse_accepted_verdicts(condition, source, accepted, evidence_policy="union_child_inputs"):
    """Removing the gate changes eligibility only. Reuse the identical gated assessment."""
    suffix = "" if evidence_policy == "union_child_inputs" else "_" + evidence_policy
    target = condition + suffix
    source += suffix
    path = canonical_path(target)
    records = load(path)
    original = load(canonical_path(source))
    for pid in accepted:
        prior = original.get(pid, {})
        if prior.get("parent_prediction") not in LABELS or records.get(pid, {}).get("parent_prediction") in LABELS:
            continue
        records[pid] = dict(parent_id=pid, condition=target, model=MODEL,
            experiment_id=f"{target}_openrouter_dev349", parent_prediction=prior["parent_prediction"],
            gold_label_eval_only=prior["gold_label_eval_only"], reused_from_condition=source,
            source_cache_key_hash=prior.get("cache_key_hash"), aggregation="llm_parent_judge",
            input_policy=prior.get("input_policy"), source_raw_response_available=bool(prior.get("raw_response")))
    if records:
        dump(path, records)


def build_ungated_h4(args, client):
    h4 = load(S / "results/raw/H4_openrouter_dev349_canonical.jsonl")
    reconstructed = load(S / "results/raw/J_ungated_h4_children.jsonl")
    decomp = {}
    for f in (S / "results/cache/decomposition").glob("*.json"):
        try: obj=json.loads(f.read_text()); key=obj.get("cache_key", {})
        except Exception: continue
        if key.get("decomposition_mode") == "C1_claim_only": decomp[key.get("parent_id")] = obj
    child_cache = S / "results/cache/hierarchical_children"
    checkpoint = S / "results/raw/J_ungated_h4_children.jsonl"
    out = {pid: row for pid, row in h4.items() if row.get("parent_prediction") in LABELS}
    ids_to_build = sorted(PARENTS)
    if args.limit:
        ids_to_build = ids_to_build[:args.limit]

    def verify_children(pid):
        parent = PARENTS[pid]
        previous = {c["child_id"]: c for c in child_records(reconstructed.get(pid, {}))}
        units = ((decomp.get(pid) or {}).get("parsed") or {}).get("subclaims") or []
        ids = list(parent["evidence_ids"])
        evidence = [(j, parent["evidence"][j]) for j in ids]
        children = []
        for i, unit in enumerate(units):
            child_id = f"{pid}-gen-{i}"
            text = unit["text"]
            prior = previous.get(child_id, {})
            if (prior.get("text") == text and prior.get("evidence_ids_presented") == ids
                    and prior.get("prediction") in LABELS):
                children.append(prior)
                continue
            prompt = (WICE_DEFINITIONS + "\n\nVerify this subclaim against the supplied source sentences. "
                      "Return JSON with label, evidence_ids, rationale.\n\nSUBCLAIM: " + text
                      + "\nEVIDENCE:\n" + format_evidence(evidence))
            entry = verify_child_cached(client=client, experiment_id="J_ungated_h4_children_dev349",
                condition="J_ungated_h4", model=MODEL, parent_id=pid, unit={"child_id": child_id},
                evidence=evidence, prompt=prompt, schema=CHILD_SCHEMA, cache_dir=child_cache,
                gold_label_eval_only=parent["gold_label"], evidence_ids=ids)
            children.append(dict(child_id=child_id, text=text, evidence_ids_presented=ids,
                prediction=entry["prediction"], raw_response=entry["final_response"],
                cache_key_hash=entry["cache_key_hash"], j_ungated_reconstructed=True))
        return dict(parent_id=pid, gold_label_eval_only=parent["gold_label"], children=children,
                    j_ungated_reconstructed=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(verify_children, pid) for pid in ids_to_build if pid not in out]
        for future in as_completed(futures):
            row = future.result()
            pid = row["parent_id"]
            reconstructed[pid] = row
            dump(checkpoint, reconstructed)
            out[pid] = row
    return out

def main():
    ap = argparse.ArgumentParser()
    conditions = [f"J{i}" for i in range(1, 9)]
    ap.add_argument("--condition", "--conditions", dest="conditions", nargs="+",
                    choices=conditions, default=conditions)
    ap.add_argument("--model", choices=[MODEL], default=MODEL)
    ap.add_argument("--full-dev", action="store_true", help="Use the Dev349 scope (J runner default)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-ungated-child-build", action="store_true")
    ap.add_argument("--judge-evidence", choices=["union_child_inputs", "union_child_inputs_flat", "union_child_citations",
                    "parent_top5", "L3", "L1"], default="union_child_inputs")
    ap.add_argument("--cache-only", action="store_true", help="Revalidate and restore saved responses offline")
    args=ap.parse_args(); client=None if args.cache_only else OpenRouterClient(MODEL)
    h1=load(S/"results/raw/H1_openrouter_dev349_canonical.jsonl"); h4_all=load(S/"results/raw/H4_openrouter_dev349_canonical.jsonl")
    h4={pid: row for pid, row in h4_all.items() if row.get("parent_prediction") is not None and row.get("children")}
    sources={"J1":(h1,"gold_h1_children_labels",False,False),"J2":(h1,"gold_h1_children_labels_rationales",True,False),"J3":(h1,"gold_h1_children_labels_rationales_evidence",True,True),"J4":(h4,"accepted_h4_llm_children_labels",False,False),"J5":(h4,"accepted_h4_llm_children_labels_rationales",True,False),"J6":(h4,"accepted_h4_llm_children_labels_rationales_evidence",True,True)}
    for c in args.conditions:
        if c in sources:
            base,policy,r,e=sources[c]; run_condition(c,base,args,client,policy,r,e)
    if any(c in args.conditions for c in ("J7","J8")):
        if "J7" in args.conditions:
            reuse_accepted_verdicts("J7", "J5", h4)
        if "J8" in args.conditions:
            reuse_accepted_verdicts("J8", "J6", h4, args.judge_evidence)
        if args.cache_only or args.skip_ungated_child_build:
            base = {**load(S/"results/raw/J_ungated_h4_children.jsonl"), **h4}
        else:
            base = build_ungated_h4(args,client)
        for c in args.conditions:
            if c=="J7": run_condition(c,base,args,client,"ungated_h4_reconstructed_shared_parent_top5",True,False)
            if c=="J8": run_condition(c,base,args,client,"ungated_h4_reconstructed_shared_parent_top5_plus_child_evidence",True,True)

if __name__=="__main__": main()
