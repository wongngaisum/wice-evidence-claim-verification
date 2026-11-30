"""Validate available checkpoints early; identical final preflight requests reuse cache."""

import hashlib, json, sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import read_jsonl, write_json
from backend import Model, make_body


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if (S / "configs/execution_lock.json").exists():
        return
    aliases = ["qwen", "llama", "mistral", "gemma"]
    params = [8, 8, 7, 12]
    repo = json.loads((S / "docs/model_repository_audit.json").read_text())
    manifest = json.loads((S / "configs/models.json").read_text())
    available = []
    for alias, n, r in zip(aliases, params, repo):
        p = R / "models/mlx_v2" / alias
        if not all(
            (p / f["name"]).exists()
            for f in r["files"]
            if f["name"] != ".gitattributes"
        ):
            continue
        manifest[alias] = {
            "repo": r["repo"],
            "revision": r["revision"],
            "path": str(p),
            "parameters_billion": n,
            "license": r["card"].get("license"),
            "quantization": json.loads((p / "config.json").read_text()).get(
                "quantization",
                json.loads((p / "config.json").read_text()).get("quantization_config"),
            ),
            "hashes": {f.name: sha(f) for f in p.iterdir() if f.is_file()},
            "lineage": r["card"].get("base_model"),
            "model_type": json.loads((p / "config.json").read_text())["model_type"],
        }
        available.append(alias)
    write_json(S / "configs/models.json", manifest)
    smoke = read_jsonl(S / "data/inputs_smoke.jsonl")
    schema = json.loads((S / "configs/output_schema.json").read_text())
    for alias in available:
        model = Model(alias)
        saved = []
        for condition in ["A1", "A2", "A3", "A4"]:
            for offset in range(0, len(smoke), model.settings["max_batch_size"]):
                group = smoke[offset : offset + model.settings["max_batch_size"]]
                tasks = [
                    {
                        "body": make_body(
                            row,
                            [(int(i), v) for i, v in row["evidence_texts"].items()],
                            condition,
                        ),
                        "schema": schema,
                        "evidence_ids": row["evidence_ids"],
                        "condition": condition,
                    }
                    for row in group
                ]
                for row, response in zip(group, model.batch(tasks)):
                    record = {
                        "model": alias,
                        "condition": condition,
                        "parent_id": row["parent_id"],
                        "valid": response["parsed"] is not None,
                        "prediction": (response["parsed"] or {}).get("verdict"),
                        "cache_key": response["key"],
                        "parse_error": response["parse_error"],
                    }
                    saved.append(record)
                    print(
                        "EARLY SMOKE",
                        alias,
                        condition,
                        row["parent_id"],
                        record["valid"],
                        flush=True,
                    )
        model.close()
        write_json(S / f"results/metrics/early_smoke_{alias}.json", saved)


if __name__ == "__main__":
    main()
