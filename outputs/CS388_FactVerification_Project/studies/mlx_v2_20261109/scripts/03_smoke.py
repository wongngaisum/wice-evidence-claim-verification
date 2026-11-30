"""Validate common evidence budgets and all five native GPU/template/output paths."""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import read_jsonl, write_json, append, digest
from backend import Model, make_body


def main():
    if (S / "configs/execution_lock.json").exists():
        print("Existing execution lock retained")
        return
    manifest = json.loads((S / "configs/models.json").read_text())
    aliases = json.loads((S / "configs/protocol.json").read_text())["models"]
    assert set(manifest) == set(aliases)
    from transformers import AutoTokenizer

    tokenizers = {
        a: AutoTokenizer.from_pretrained(manifest[a]["path"], local_files_only=True)
        for a in aliases
    }
    for split in ["dev", "confirmation", "smoke"]:
        target = S / f"data/common_{split}.jsonl"
        if target.exists():
            continue
        for row in read_jsonl(S / f"data/inputs_{split}.jsonl"):
            cap = 900
            while True:
                evidence = [
                    (i, row["evidence_texts"][str(i)][:cap])
                    for i in row["evidence_ids"]
                ]
                lengths = {}
                for alias, tok in tokenizers.items():
                    opts = {"enable_thinking": False} if alias == "qwen" else {}
                    lengths[alias] = max(
                        len(
                            tok.apply_chat_template(
                                [
                                    {
                                        "role": "user",
                                        "content": make_body(row, evidence, c),
                                    }
                                ],
                                tokenize=True,
                                add_generation_prompt=True,
                                **opts,
                            )
                        )
                        for c in ["A1", "A2", "A3", "A4"]
                    )
                if max(lengths.values()) <= 3072:
                    break
                cap -= 100
                if cap < 100:
                    raise ValueError(
                        "Cannot fit common evidence budget without dropping passages"
                    )
            append(
                target,
                row
                | {
                    "evidence_texts": dict(evidence),
                    "sentence_chars_actual": cap,
                    "truncated_ids": sorted(
                        set(row["truncated_ids"])
                        | {
                            i
                            for i in row["evidence_ids"]
                            if len(row["evidence_texts"][str(i)]) > cap
                        }
                    ),
                    "max_input_tokens_by_model": lengths,
                },
            )
    schema = json.loads((S / "configs/output_schema.json").read_text())
    smoke = read_jsonl(S / "data/common_smoke.jsonl")
    successes = {}
    for alias in aliases:
        model = Model(alias)
        records = []
        for condition in ["A1", "A2", "A3", "A4"]:
            for offset in range(0, len(smoke), model.settings["max_batch_size"]):
                batch = smoke[offset : offset + model.settings["max_batch_size"]]
                tasks = [
                    {
                        "body": make_body(
                            row,
                            [(int(k), v) for k, v in row["evidence_texts"].items()],
                            condition,
                        ),
                        "schema": schema,
                        "evidence_ids": row["evidence_ids"],
                        "condition": condition,
                    }
                    for row in batch
                ]
                for row, c in zip(batch, model.batch(tasks)):
                    rec = {
                        "model": alias,
                        "condition": condition,
                        "example_id": row["example_id"],
                        "valid": c["parsed"] is not None,
                        "cache_key": c["key"],
                        "prediction": (c["parsed"] or {}).get("verdict"),
                        "gold_label": row["gold_label"],
                        "model_calls": c["model_calls"],
                        "input_tokens": c["input_tokens"],
                        "output_tokens": c["output_tokens"],
                        "parse_error": c["parse_error"],
                    }
                    records.append(rec)
                    print(
                        "SMOKE",
                        alias,
                        condition,
                        row["example_id"],
                        rec["valid"],
                        flush=True,
                    )
        model.close()
        write_json(S / f"results/metrics/smoke_{alias}.json", records)
        successes[alias] = sum(x["valid"] for x in records)
        # A failed case remains saved; no model is declared ready if any prompt condition cannot emit valid output.
        if any(
            not any(x["valid"] for x in records if x["condition"] == c)
            for c in ["A1", "A2", "A3", "A4"]
        ):
            raise ValueError(
                f"{alias}: a whole prompt condition failed smoke validation"
            )
    lock = {
        "protocol_hash": digest(json.loads((S / "configs/protocol.json").read_text())),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ["mlx", "mlx-lm", "transformers", "tokenizers", "jsonschema"]
        },
        "smoke_valid_counts": successes,
        "smoke_total_each": 24,
        "root_dependency_hashes": {
            name: hashlib.sha256((R / name).read_bytes()).hexdigest()
            for name in [
                "src/common.py",
                "src/retrieval.py",
                "configs/base.yaml",
                "models/bge_revision.txt",
                "data/raw/claim_train.jsonl",
                "data/raw/claim_dev.jsonl",
                "data/raw/repository_revision.txt",
            ]
            + [
                str(p.relative_to(R))
                for p in (R / "models/bge").rglob("*")
                if p.is_file() and ".cache" not in p.parts
            ]
        },
        "hashes": {
            str(p.relative_to(S)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ["src", "prompts", "configs", "data"]
            for p in (S / folder).rglob("*")
            if p.is_file()
            and p.suffix in [".py", ".json", ".txt", ".jsonl"]
            and "pre_freeze_audit_snapshot" not in p.parts
        },
        "gpu": "native MLX GPU actual inference; per-model template records in docs/tokenizer_*.json",
    }
    for filename in ["scripts/04_run.py", "scripts/03_smoke.py"]:
        lock["hashes"][filename] = hashlib.sha256(
            (S / filename).read_bytes()
        ).hexdigest()
    write_json(S / "configs/execution_lock.json", lock)
    print(
        "SMOKE COMPLETE: execution configuration locked before any Dev prediction",
        flush=True,
    )


if __name__ == "__main__":
    main()
