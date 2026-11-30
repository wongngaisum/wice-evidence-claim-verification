"""Frozen L1, L2 and large-context J8 on the v2 confirmation IDs."""
import argparse
import importlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

j = importlib.import_module("13_run_j_series")
h = importlib.import_module("04_run_hierarchical")
l = importlib.import_module("08_run_evidence_length")
from src.common import digest, read_jsonl
from prompt_builder import parent_prompt, child_prompt

S = j.S
PROJECT = S.parents[3] / "outputs/CS388_FactVerification_Project"
OUT = S / "results/confirmation200"
MODEL = j.MODEL
rank_lock = threading.Lock()
retriever = None


def cohort():
    reserved = read_jsonl(PROJECT / "studies/mlx_v2_20261109/data/inputs_confirmation.jsonl")
    raw = {r["meta"]["id"]: r for r in read_jsonl(PROJECT / "data/raw/claim_train.jsonl")}
    parents = {}
    for r in reserved:
        pid = r["parent_id"]
        source = raw[pid]
        assert source["claim"] == r["claim"] and source["label"] == r["gold_label"]
        assert r["evidence_ids"] == r["full_rankings"]["hybrid"][:5]
        parents[pid] = dict(claim=r["claim"], gold_label=r["gold_label"], evidence_ids=r["evidence_ids"],
                            evidence=source["evidence"], meta=source["meta"])
    assert len(parents) == len(reserved) == 200
    return parents


def infrastructure_check(response):
    error = response.get("validation_error") or ""
    if error.startswith(("HTTP ", "<urlopen error")) or "timed out" in error:
        raise RuntimeError(error)


def verdict(client, name, pid, prompt, ids):
    entry = j.verify_parent_cached(client=client, experiment_id=name+"_openrouter_confirmation200",
        condition=name, model=MODEL, parent_id=pid, prompt=prompt, schema=j.SCHEMA,
        cache_dir=l.CACHE_DIR, evidence_ids=ids)
    infrastructure_check(entry["raw_response"])
    return dict(parent_prediction=entry["prediction"], cache_key_hash=entry["cache_key_hash"],
                evidence_ids_presented=ids)


def children_for(client, pid, row, *, reconstruct=False):
    global retriever
    decomp = h.fetch_decomposition_cached(client=client, experiment_id=("C1" if reconstruct else "H4")+"_openrouter_confirmation200",
        context_aware=False, model=MODEL, parent_id=pid, claim=row["claim"], meta=row["meta"],
        schema=h.SCHEMA_DECOMP, cache_dir=h.DECOMP_CACHE)
    infrastructure_check(decomp["raw_response"])
    safe = decomp["aggregate_safe"] and not reconstruct
    children = []
    if decomp["success"]:
        for unit in h.subclaims_to_units(pid,decomp["parsed"]["subclaims"]):
            ids = row["evidence_ids"]
            if safe:
                with rank_lock:
                    if retriever is None:
                        retriever = h.Retriever()
                    ids = h.child_evidence_ids("H4",row,unit,retriever,child_gold=unit)
            evidence = [(i,row["evidence"][i]) for i in ids]
            prompt = child_prompt(unit["text"],evidence) if safe else (
                j.WICE_DEFINITIONS+"\n\nVerify this subclaim against the supplied source sentences. "
                "Return JSON with label, evidence_ids, rationale.\n\nSUBCLAIM: "+unit["text"]+
                "\nEVIDENCE:\n"+j.format_evidence(evidence))
            condition = "H4" if safe else "J_ungated_h4"
            child = j.verify_child_cached(client=client,experiment_id=condition+"_confirmation200",
                condition=condition,model=MODEL,parent_id=pid,unit=unit,evidence=evidence,
                prompt=prompt,schema=j.CHILD_SCHEMA,cache_dir=h.CHILD_CACHE_DIR,
                gold_label_eval_only=None,evidence_ids=ids)
            infrastructure_check(child["final_response"])
            children.append(dict(child_id=unit["child_id"],text=unit["text"],prediction=child["prediction"],
                evidence_ids_presented=ids,raw_response=child["final_response"],cache_key_hash=child["cache_key_hash"]))
    return children,safe,decomp["cache_key_hash"]


def one(client,name,pid,row,prior=None):
    ids,_ = l.l_condition_evidence_ids("L1" if name=="J8_L1" else name,row,None,l.PROTO)
    evidence = [(i,row["evidence"][i]) for i in ids]
    record = dict(parent_id=pid,condition=name,gold_label_eval_only=row["gold_label"],parent_prediction=None)
    if name=="J8_L1":
        if prior and prior.get("children") and prior.get("cache_key_hash"):
            # Resume the ungated step after an already attempted gated judge.
            if not prior["aggregate_safe"] or prior.get("gated_judge_cache_key"):
                return prior
            children = prior["children"]
            prompt = j.judge_prompt("J8",row,children,True,False)
            prompt += "\nPARENT EVIDENCE:\n"+j.format_evidence(evidence)
            retry = verdict(client,"J8_L1_ungated_prompt",pid,prompt,ids)
            return dict(prior,**retry,gated_judge_cache_key=prior["cache_key_hash"])
        if prior and prior.get("reconstructed"):
            return prior
        if prior and not prior.get("children"):
            children,safe,key = children_for(client,pid,row,reconstruct=True)
            record.update(reconstructed=True,h4_decomposition_cache_key=prior["decomposition_cache_key"])
        else:
            children,safe,key = children_for(client,pid,row)
            if not children:
                record.update(reconstructed=True,h4_decomposition_cache_key=key)
                children,safe,key = children_for(client,pid,row,reconstruct=True)
        record.update(children=children,aggregate_safe=safe,decomposition_cache_key=key)
        if not children or any(c["prediction"] not in j.LABELS for c in children):
            return dict(record,validation_error="incomplete_children")
        # Dev J8 inherits successful gated J6 verdicts on accepted parents.
        prompt = j.judge_prompt("J6" if safe else "J8",row,children,True,False)
        prompt += "\nPARENT EVIDENCE:\n"+j.format_evidence(evidence)
    else:
        prompt = parent_prompt("P1",row["claim"],evidence,meta=row["meta"])
    result = verdict(client,name,pid,prompt,ids)
    if name == "J8_L1" and safe and not result["parent_prediction"]:
        # The Dev J8 runner fills gaps left by the gated large-context judge.
        retry_prompt = j.judge_prompt("J8",row,children,True,False)
        retry_prompt += "\nPARENT EVIDENCE:\n"+j.format_evidence(evidence)
        record["gated_judge_cache_key"] = result["cache_key_hash"]
        result = verdict(client,"J8_L1_ungated_prompt",pid,retry_prompt,ids)
    return dict(record,**result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=200)
    args=parser.parse_args()
    parents=cohort()
    OUT.mkdir(parents=True,exist_ok=True)
    ids=sorted(parents)
    freeze=dict(ids=ids,conditions=["L1","L2","J8_L1"],model=MODEL,workers=8,
        paired_contrasts=["L1-L2","J8_L1-L1"],bootstrap_parents=10000,
        protocol_sha256=digest(l.PROTO),accepted_prompt="J6",rejected_prompt="J8")
    path=OUT/"freeze.json"
    if path.exists():
        assert json.loads(path.read_text())==freeze
    else:
        path.write_text(json.dumps(freeze,indent=2))
    client=j.OpenRouterClient(MODEL)
    for name in freeze["conditions"]:
        path=OUT/(name+"_canonical.jsonl")
        saved=j.load(path)
        pending=[p for p in ids[:args.limit] if saved.get(p,{}).get("parent_prediction") not in j.LABELS]
        with ThreadPoolExecutor(max_workers=8) as pool:
            queue=iter(pending)
            active={pool.submit(one,client,name,p,parents[p],saved.get(p)) for _,p in zip(range(8),queue)}
            while active:
                f=next(as_completed(active))
                active.remove(f)
                record=f.result()
                saved[record["parent_id"]]=record
                j.dump(path,saved)
                if len(saved)%10==0: print(name,len(saved),flush=True)
                if (p:=next(queue,None)) is not None:
                    active.add(pool.submit(one,client,name,p,parents[p],saved.get(p)))


if __name__=="__main__":
    main()
