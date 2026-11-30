"""Resumable API zero-evidence baseline on frozen Dev and confirmation parents."""
import argparse
import importlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

base = importlib.import_module("16_run_confirmation")
j = base.j
S = base.S
MODEL = base.MODEL
PROMPT = (S/"prompts/closed_book_parent.txt").read_text()


def run_one(client, scope, pid, row):
    name = "B0"
    prompt = PROMPT + "\n\nCLAIM: " + row["claim"]
    entry = j.verify_parent_cached(
        client=client, experiment_id=f"{name}_openrouter_{scope}",
        condition=name, model=MODEL, parent_id=pid, prompt=prompt,
        schema=j.SCHEMA, cache_dir=S/"results/cache/parent_verify",
        evidence_ids=[],
    )
    response = entry["raw_response"]
    base.infrastructure_check(response)
    return {
        "experiment_id": f"{name}_openrouter_{scope}",
        "parent_id": pid, "condition": name, "model": MODEL,
        "gold_label_eval_only": row["gold_label"],
        "parent_prediction": entry["prediction"],
        "evidence_ids_presented": [],
        "cache_key_hash": entry["cache_key_hash"],
        "validation_errors": entry.get("validation",{}).get("errors",[]),
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scope",choices=["dev349","confirmation200"],required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.scope=="confirmation200":
        parents=base.cohort()
        expected=json.loads((base.OUT/"freeze.json").read_text())["ids"]
        path=base.OUT/"B0_canonical.jsonl"
    else:
        parents={r["parent_id"]:r for r in j.load(S/"data/parents_dev.jsonl").values()}
        expected=sorted(parents)
        path=S/"results/raw/B0_openrouter_dev349_canonical.jsonl"
    assert sorted(parents)==expected
    target=expected[:args.limit] if args.limit else expected
    done=j.load(path)
    pending=[pid for pid in target if pid not in done]
    client=j.OpenRouterClient(MODEL)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        queue=iter(pending)
        active={pool.submit(run_one,client,args.scope,pid,parents[pid]) for _,pid in zip(range(args.workers),queue)}
        while active:
            future=next(as_completed(active))
            active.remove(future)
            row=future.result()
            done[row["parent_id"]]=row
            j.dump(path,done)
            if len(done)%25==0 or args.limit==1:
                print(args.scope,len(done),"/",len(target),flush=True)
            if (pid:=next(queue,None)) is not None:
                active.add(pool.submit(run_one,client,args.scope,pid,parents[pid]))


if __name__=="__main__":
    main()
