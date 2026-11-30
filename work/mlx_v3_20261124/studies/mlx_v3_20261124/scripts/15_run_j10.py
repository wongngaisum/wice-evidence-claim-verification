"""Relation-preserving decomposition on the explicit H4 reject cohort, with frozen J9 downstream inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import runpy

j = runpy.run_path(str(Path(__file__).with_name("13_run_j_series.py")))
from src.common import digest, write_json
from structured_validate import validate_against_schema

S, MODEL = j["S"], j["MODEL"]
CACHE = S / "results/cache"
TEMPLATE = (S/"prompts/J10_decomposition.txt").read_text().strip()
SCHEMA = json.loads((S/"configs/schemas/decomposition.json").read_text())
OLD = j["load"](S/"results/raw/J_ungated_h4_children.jsonl")
A = j["load"](j["canonical_path"]("J8_L1"))
B = j["load"](j["canonical_path"]("L1"))
OUT = S/"results/raw/J10_openrouter_h4reject126_canonical.jsonl"


def check_service(response):
    error = response.get("validation_error") or ""
    if error.startswith(("HTTP 401", "HTTP 402", "HTTP 403")):
        raise RuntimeError(error.split("metadata")[0][:250])


def decompose(client, pid, claim):
    prompt = TEMPLATE + "\n\nCLAIM: " + claim
    path = CACHE/"j10_decomposition"/(digest([pid,MODEL,prompt,SCHEMA])+".json")
    previous_attempts=[]
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["success"]:
            return saved
        previous_attempts=[*saved.get("previous_attempts",[]), saved["response"]]
    response = client.chat_json_hierarchical(prompt, SCHEMA, schema_name="j10_decomposition")
    parsed = response.get("parsed") or {}
    errors = validate_against_schema(parsed, SCHEMA)
    units = parsed.get("subclaims") or []
    if not errors and (not units or any(not u["text"].strip() or not u["source_span"]
                                       or u["source_span"] not in claim for u in units)):
        errors.append("empty units, blank text, or source span absent from claim")
    saved = dict(parent_id=pid, model=MODEL, prompt=prompt, response=response, previous_attempts=previous_attempts, errors=errors, success=not errors)
    write_json(path,saved)
    check_service(response)
    return saved


def judge_message(parent, children, evidence):
    return j["judge_prompt"]("J8",parent,children,True,False)+"\nPARENT EVIDENCE:\n"+j["format_evidence"](evidence)


def one(pid):
    parent=j["PARENTS"][pid]
    client=j["OpenRouterClient"](MODEL)
    record=dict(parent_id=pid,condition="J10",model=MODEL,gold_label_eval_only=parent["gold_label"],
                parent_prediction=None,children=[])
    dec=decompose(client,pid,parent["claim"])
    if not dec["success"]:
        return dict(record,validation_error=dec["errors"])
    units=dec["response"]["parsed"]["subclaims"]
    record["units"]=units
    ids=parent["evidence_ids"]
    evidence=[(k,parent["evidence"][k]) for k in ids]
    for n,u in enumerate(units):
        text=u["text"]
        child_id=f"{pid}-gen-{n}"
        match=next((c for c in OLD[pid]["children"] if c["text"]==text
                    and c["evidence_ids_presented"]==ids and c["prediction"] in j["LABELS"]),None)
        if match:
            child=dict(match,child_id=child_id,reused_j9_child=True)
        else:
            prompt=(j["WICE_DEFINITIONS"]+"\n\nVerify this subclaim against the supplied source sentences. "
                    "Return JSON with label, evidence_ids, rationale.\n\nSUBCLAIM: "+text+
                    "\nEVIDENCE:\n"+j["format_evidence"](evidence))
            entry=j["verify_child_cached"](client=client,experiment_id="J10_h4reject126",
                condition="J10_"+digest(prompt),model=MODEL,parent_id=pid,unit={"child_id":child_id},
                evidence=evidence,prompt=prompt,schema=j["CHILD_SCHEMA"],cache_dir=CACHE/"hierarchical_children",
                gold_label_eval_only=parent["gold_label"],evidence_ids=ids)
            child=dict(child_id=child_id,text=text,prediction=entry["prediction"],raw_response=entry["final_response"],
                       evidence_ids_presented=ids,cache_key_hash=entry["cache_key_hash"])
            check_service(child["raw_response"])
        record["children"].append(child)
    if any(c["prediction"] not in j["LABELS"] for c in record["children"]):
        return dict(record,validation_error="incomplete_child_assessments")
    big_ids=B[pid]["evidence_ids_presented"]
    big=[(k,parent["evidence"][k]) for k in big_ids]
    prompt=judge_message(parent,record["children"],big)
    old=A[pid]
    if (old.get("parent_prediction") in j["LABELS"] and old.get("children")
            and old.get("evidence_ids_presented")==big_ids and judge_message(parent,old["children"],big)==prompt):
        return dict(record,parent_prediction=old["parent_prediction"],reused_from="J8_L1",
                    evidence_ids_presented=big_ids,raw_response=old.get("raw_response"))
    entry=j["verify_parent_cached"](client=client,experiment_id="J10_h4reject126",
        condition="J10_"+digest(prompt),model=MODEL,parent_id=pid,prompt=prompt,schema=j["SCHEMA"],
        cache_dir=CACHE/"parent_verify",evidence_ids=big_ids)
    check_service(entry["raw_response"])
    return dict(record,parent_prediction=entry["prediction"],raw_response=entry["raw_response"],
                validation=entry["validation"],evidence_ids_presented=big_ids,cache_key_hash=entry["cache_key_hash"])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    h=j["load"](j["canonical_path"]("H4"))
    ids=sorted(pid for pid,r in h.items() if r.get("aggregation_skipped_reason")=="decomposition_not_aggregate_safe")
    assert len(ids)==126 and all(pid in A and pid in B for pid in ids)
    done=j["load"](OUT)
    queue=iter(pid for pid in ids[:args.limit] if done.get(pid,{}).get("parent_prediction") not in j["LABELS"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active={pool.submit(one,pid) for _,pid in zip(range(args.workers),queue)}
        while active:
            future=next(as_completed(active))
            active.remove(future)
            row=future.result()
            done[row["parent_id"]]=row
            j["dump"](OUT,done)
            if len(done)%10==0 or args.limit or len(done)==len(ids):
                print("saved",len(done),"valid",sum(x.get("parent_prediction") in j["LABELS"] for x in done.values()),flush=True)
            if (pid:=next(queue,None)) is not None:
                active.add(pool.submit(one,pid))
    if args.limit and not all(done[i].get("parent_prediction") in j["LABELS"] for i in ids[:args.limit]):
        raise RuntimeError("smoke did not produce a valid result")


if __name__=="__main__":
    main()
