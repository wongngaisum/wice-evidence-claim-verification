#!/usr/bin/env python3
"""Build resumable child assessments for H4 safety-gate rejects."""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
S=Path(__file__).resolve().parents[1]; R=S.parents[1]
sys.path.insert(0,str(R)); sys.path.insert(0,str(S/"src"))
from openrouter_client import OpenRouterClient
from prompt_builder import WICE_DEFINITIONS, format_evidence
MODEL="deepseek/deepseek-v4.1-flash"; LABELS={"supported","partially_supported","not_supported"}
CHILD_SCHEMA=json.loads((S/"configs/schemas/child_verdict.json").read_text())
parents={r["parent_id"]:r for r in (json.loads(x) for x in (S/"data/parents_dev.jsonl").read_text().splitlines() if x.strip())}
def load(path): return {r["parent_id"]:r for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())} if path.exists() else {}
def save(path, rows):
    tmp=path.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(rows[k],ensure_ascii=False)+"\n" for k in sorted(rows))); tmp.replace(path)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--workers",type=int,default=8); args=ap.parse_args()
    h4=load(S/"results/raw/H4_openrouter_dev349_canonical.jsonl"); decomp={}
    for f in (S/"results/cache/decomposition").glob("*.json"):
        o=json.loads(f.read_text()); k=o.get("cache_key",{})
        if k.get("decomposition_mode")=="C1_claim_only": decomp[k.get("parent_id")]=o
    outpath=S/"results/raw/J_ungated_h4_children.jsonl"; done=load(outpath); todo=[]
    for pid,p in parents.items():
        if pid in h4 and h4[pid].get("parent_prediction") is not None: continue
        if pid not in done: todo.append(pid)
    def one(pid):
        p=parents[pid]; units=((decomp.get(pid) or {}).get("parsed") or {}).get("subclaims") or []; ids=list(p.get("evidence_ids",[])); client=OpenRouterClient(MODEL); children=[]
        for i,u in enumerate(units):
            text=u.get("text",""); prompt=WICE_DEFINITIONS+"\n\nVerify this subclaim against the supplied source sentences. Return JSON with label, evidence_ids, rationale.\n\nSUBCLAIM: "+text+"\nEVIDENCE:\n"+format_evidence([(j,p["evidence"][j]) for j in ids if j<len(p.get("evidence",[]))]); resp=client.chat_json_hierarchical(prompt,CHILD_SCHEMA,"j_ungated_child"); parsed=resp.get("parsed") or {}
            children.append({"child_id":f"{pid}-gen-{i}","text":text,"evidence_ids_presented":ids,"prediction":parsed.get("label") if parsed.get("label") in LABELS else None,"raw_response":resp,"j_ungated_reconstructed":True})
        return pid,{"parent_id":pid,"gold_label_eval_only":p["gold_label"],"children":children,"j_ungated_reconstructed":True}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(one,pid) for pid in todo]
        for n,f in enumerate(as_completed(fs),1):
            pid,row=f.result(); done[pid]=row; save(outpath,done); print(n,"/",len(todo),pid,flush=True)
    print("completed",len(done),"reconstructed parents")
if __name__=="__main__": main()
