"""Explicit effort=none confirmation, checked against the frozen direct-arm inputs."""
import argparse
import importlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

base = importlib.import_module("16_run_confirmation")
j, l = base.j, base.l


class ThinkingOff(j.OpenRouterClient):
    def _request(self, body):
        assert body["reasoning"] == {"effort": "none"}
        payload = super()._request(body)
        self.returned_usage = payload.get("usage") or {}
        return payload

    def _one_chat_json(self, messages, schema, schema_name, max_tokens, reasoning_effort=None):
        self.returned_usage = {}
        response = super()._one_chat_json(messages, schema, schema_name, max_tokens, "none")
        response["usage"] = self.returned_usage
        return response


def predict(condition, pid, row, reference):
    name = condition + "_off"
    ids, _ = l.l_condition_evidence_ids(condition, row, None, l.PROTO)
    assert ids == reference["evidence_ids_presented"]
    assert row["gold_label"] == reference["gold_label_eval_only"]
    evidence = [(i, row["evidence"][i]) for i in ids]
    prompt = base.parent_prompt("P1", row["claim"], evidence, meta=row["meta"])
    entry = j.verify_parent_cached(client=ThinkingOff(base.MODEL), experiment_id=name+"_openrouter_confirmation200",
        condition=name, model=base.MODEL, parent_id=pid, prompt=prompt, schema=j.SCHEMA,
        cache_dir=l.CACHE_DIR, evidence_ids=ids)
    response = entry["raw_response"]
    base.infrastructure_check(response)
    counts = []
    for item in entry["parent_call_log"]:
        call = item["response"]
        assert call["reasoning_effort"] == "none" and "reasoning" in call["request_body_keys"]
        details = call["usage"].get("completion_tokens_details") or {}
        counts.append(details.get("reasoning_tokens"))
    return dict(parent_id=pid, condition=name, gold_label_eval_only=row["gold_label"],
        parent_prediction=entry["prediction"], evidence_ids_presented=ids,
        cache_key_hash=entry["cache_key_hash"], attempt_reasoning_tokens=counts,
        zero_verified=bool(counts) and all(type(t) is int and t==0 for t in counts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--limit",type=int,default=200)
    args=p.parse_args()
    parents=base.cohort()
    ids=json.loads((base.OUT/"freeze.json").read_text())["ids"]
    assert sorted(parents)==ids
    for condition in ("L1","L2"):
        source=j.load(base.OUT/(condition+"_canonical.jsonl"))
        assert sorted(source)==ids
        path=base.OUT/(condition+"_off_canonical.jsonl")
        done=j.load(path)
        pending=iter(pid for pid in ids[:args.limit] if pid not in done)
        with ThreadPoolExecutor(max_workers=8) as pool:
            def submit(pid):
                return pool.submit(predict,condition,pid,parents[pid],source[pid])
            active={submit(pid) for _,pid in zip(range(8),pending)}
            while active:
                f=next(as_completed(active))
                active.remove(f)
                record=f.result()
                done[record["parent_id"]]=record
                j.dump(path,done)
                if args.limit==1 or len(done)%25==0:
                    print(condition,len(done),record["attempt_reasoning_tokens"],flush=True)
                if args.limit==1 and not record["zero_verified"]:
                    raise ValueError("Smoke response did not verify zero reasoning")
                if (pid:=next(pending,None)) is not None:
                    active.add(submit(pid))


if __name__=="__main__":
    main()
