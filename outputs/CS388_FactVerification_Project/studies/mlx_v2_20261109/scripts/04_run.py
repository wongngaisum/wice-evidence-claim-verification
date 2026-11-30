"""Resumable all-parent MLX experiments. No access to old Test predictions."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import read_jsonl, append, digest, load
from backend import Model, make_body, decomp_schema, adherence


def check_lock():
    lock = json.loads((S / "configs/execution_lock.json").read_text())
    changed = [
        p
        for p, h in lock["hashes"].items()
        if hashlib.sha256((S / p).read_bytes()).hexdigest() != h
    ]
    if changed:
        raise ValueError(f"Locked inference inputs changed: {changed}")
    changed_root = [
        p
        for p, h in lock["root_dependency_hashes"].items()
        if hashlib.sha256((R / p).read_bytes()).hexdigest() != h
    ]
    if changed_root:
        raise ValueError(
            f"Locked dataset/retrieval dependencies changed: {changed_root}"
        )


def verify(alias, condition, split="dev", evidence_mode="D1", model=None):
    check_lock()
    if split == "confirmation":
        chosen = json.loads((S / "configs/selection_lock.json").read_text())
        assert condition == chosen["common_condition"] or (
            condition == "closed" and alias == chosen["best_individual"]
        )
        if evidence_mode == "D2":
            assert alias == chosen["best_individual"]
    name = f"{evidence_mode}_{condition}_{alias}_{split}"
    source = (
        S / f"data/{'decomposed' if evidence_mode == 'D2' else 'common'}_{split}.jsonl"
    )
    rows = read_jsonl(source)
    expected = 349 if split == "dev" else 200 if split == "confirmation" else 6
    assert len(rows) == expected
    config = {
        "model": alias,
        "condition": condition,
        "split": split,
        "evidence_mode": evidence_mode,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "execution_lock_sha256": hashlib.sha256(
            (S / "configs/execution_lock.json").read_bytes()
        ).hexdigest(),
    }
    ch = digest(config)
    path = S / f"results/raw/{name}.jsonl"
    done = read_jsonl(path, recover_trailing=True)
    assert all(r["config_hash"] == ch for r in done), (
        "Refusing changed experiment configuration"
    )
    assert len({r["example_id"] for r in done}) == len(done)
    ids = {r["example_id"] for r in done}
    if len(done) == len(rows):
        return
    own = model is None
    if own:
        model = Model(alias)
    schema = json.loads((S / "configs/output_schema.json").read_text())
    pending = [(n, row) for n, row in enumerate(rows) if row["example_id"] not in ids]
    for offset in range(0, len(pending), model.settings["max_batch_size"]):
        batch = pending[offset : offset + model.settings["max_batch_size"]]
        tasks = []
        for n, row in batch:
            evidence = (
                []
                if condition == "closed"
                else [(i, row["evidence_texts"][str(i)]) for i in row["evidence_ids"]]
            )
            tasks.append(
                {
                    "body": make_body(row, evidence, condition),
                    "schema": schema,
                    "evidence_ids": [i for i, _ in evidence],
                    "condition": condition,
                }
            )
        responses = model.batch(tasks)
        for (n, row), response in zip(batch, responses):
            evidence = (
                []
                if condition == "closed"
                else [(i, row["evidence_texts"][str(i)]) for i in row["evidence_ids"]]
            )
            parsed = response["parsed"] or {}
            record = {
                "experiment_id": name,
                "example_id": row["example_id"],
                "parent_id": row["parent_id"],
                "split": split,
                "dataset": "WiCE",
                "claim": row["claim"],
                "gold_label": row["gold_label"],
                "prediction": parsed.get("verdict"),
                "parsed": parsed,
                "adherence_issues": adherence(parsed, condition),
                "model": model.manifest,
                "backend": "MLX GPU",
                "condition": condition,
                "evidence_mode": evidence_mode,
                "evidence_ids": [i for i, _ in evidence],
                "evidence_texts": dict(evidence),
                "truncated_evidence_ids": []
                if condition == "closed"
                else row.get("truncated_ids", []),
                "sentence_chars_actual": row.get("sentence_chars_actual", 900),
                "pool_hash": row["pool_hash"],
                "cache_keys": [response["key"]],
                "model_calls": response["model_calls"],
                "new_model_calls": response["new_model_calls"],
                "input_tokens": response["input_tokens"],
                "output_tokens": response["output_tokens"],
                "parse_error": response["parse_error"],
                "config": config,
                "config_hash": ch,
                "generated_subclaims": row.get("generated_subclaims", []),
            }
            if evidence_mode == "D2":
                for key in ["model_calls", "input_tokens", "output_tokens"]:
                    record["verification_" + key] = record[key]
                    record["decomposition_" + key] = row[key]
                    record[key] += row[key]
                record["cache_keys"] += row["cache_keys"]
                record["decomposition_model"] = json.loads(
                    (S / "configs/models.json").read_text()
                )["qwen"]
                record["decomposition_fallback"] = row["decomposition_fallback"]
            append(path, record)
            print(
                name,
                n + 1,
                len(rows),
                row["example_id"],
                record["prediction"],
                flush=True,
            )
    if own:
        model.close()


def decompose(split, model=None):
    check_lock()
    rows = read_jsonl(S / f"data/common_{split}.jsonl")
    path = S / f"results/raw/decomposition_qwen_{split}.jsonl"
    done = {r["example_id"] for r in read_jsonl(path, recover_trailing=True)}
    own = model is None
    if len(done) == len(rows):
        return
    if own:
        model = Model("qwen")
    prompt = (S / "prompts/decomposition.txt").read_text()
    pending = [(n, row) for n, row in enumerate(rows) if row["example_id"] not in done]
    for offset in range(0, len(pending), model.settings["max_batch_size"]):
        batch = pending[offset : offset + model.settings["max_batch_size"]]
        tasks = [
            {
                "body": prompt + "\nCLAIM:\n" + row["claim"],
                "schema": decomp_schema(),
                "max_tokens": 768,
                "condition": "decomposition",
            }
            for n, row in batch
        ]
        responses = model.batch(tasks)
        for (n, row), c in zip(batch, responses):
            subs = (c["parsed"] or {}).get("subclaims", [])
            valid = bool(subs) and all(
                s["source_span"] and s["source_span"] in row["claim"] for s in subs
            )
            # This validates provenance, not semantic faithfulness; retrieval falls back, never invents annotation alignment.
            unique = (
                list(dict.fromkeys(s["text"] for s in subs))
                if valid
                else [row["claim"]]
            )
            append(
                path,
                {
                    "example_id": row["example_id"],
                    "parent_id": row["parent_id"],
                    "claim": row["claim"],
                    "split": split,
                    "generated_subclaims": subs,
                    "queries": unique,
                    "source_spans_valid": valid,
                    "decomposition_fallback": not valid,
                    "model_calls": c["model_calls"],
                    "new_model_calls": c["new_model_calls"],
                    "input_tokens": c["input_tokens"],
                    "output_tokens": c["output_tokens"],
                    "cache_keys": [c["key"]],
                    "parse_error": c["parse_error"],
                },
            )
            print(
                "DECOMPOSE",
                split,
                n + 1,
                len(rows),
                row["example_id"],
                len(unique),
                "fallback",
                not valid,
                flush=True,
            )
    if own:
        model.close()


def retrieve_decomposed(split):
    check_lock()
    from src.retrieval import Retriever, rrf, metrics
    from transformers import AutoTokenizer

    m = json.loads((S / "configs/models.json").read_text())
    tokens = {
        a: AutoTokenizer.from_pretrained(v["path"], local_files_only=True)
        for a, v in m.items()
    }
    originals = {
        r["meta"]["id"]: r for r in load("claim", "dev" if split == "dev" else "train")
    }
    base = {r["example_id"]: r for r in read_jsonl(S / f"data/common_{split}.jsonl")}
    path = S / f"data/decomposed_{split}.jsonl"
    done = {r["example_id"] for r in read_jsonl(path, recover_trailing=True)}
    decomps = read_jsonl(S / f"results/raw/decomposition_qwen_{split}.jsonl")
    assert len(decomps) == len(base)
    retriever = Retriever()
    for n, d in enumerate(decomps):
        if d["example_id"] in done:
            continue
        row = originals[d["example_id"]]
        rankings = [retriever.rank(q, row["evidence"])["hybrid"] for q in d["queries"]]
        ranking = rrf(rankings, 60)
        ids = ranking[:5]
        cap = 900
        while True:
            evidence = [(i, row["evidence"][i][:cap]) for i in ids]
            lengths = []
            for alias, tok in tokens.items():
                opts = {"enable_thinking": False} if alias == "qwen" else {}
                lengths.append(
                    len(
                        tok.apply_chat_template(
                            [
                                {
                                    "role": "user",
                                    "content": make_body(
                                        base[d["example_id"]], evidence, "A4"
                                    ),
                                }
                            ],
                            tokenize=True,
                            add_generation_prompt=True,
                            **opts,
                        )
                    )
                )
            if max(lengths) <= 3072:
                break
            cap -= 100
            if cap < 100:
                raise ValueError("D2 common evidence budget cannot fit")
        out = (
            base[d["example_id"]]
            | d
            | {
                "evidence_ids": ids,
                "evidence_texts": dict(evidence),
                "sentence_chars_actual": cap,
                "truncated_ids": [i for i in ids if len(row["evidence"][i]) > cap],
                "fused_rankings": ranking,
                "retrieval_metrics": metrics(ranking, row),
                "query_count": len(d["queries"]),
            }
        )
        append(path, out)
        print("D2 RETRIEVE", split, n + 1, len(decomps), d["example_id"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["verify", "decompose", "retrieve"])
    p.add_argument("--model", default="qwen")
    p.add_argument("--condition", default="A1")
    p.add_argument("--split", default="dev", choices=["dev", "confirmation"])
    p.add_argument("--evidence", default="D1", choices=["D1", "D2"])
    a = p.parse_args()
    if a.task == "verify":
        verify(a.model, a.condition, a.split, a.evidence)
    elif a.task == "decompose":
        decompose(a.split)
    else:
        retrieve_decomposed(a.split)
