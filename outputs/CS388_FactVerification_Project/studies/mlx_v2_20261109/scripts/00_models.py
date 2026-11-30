"""Download pinned public checkpoints; convert original DeepSeek locally, never upload."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
from src.common import write_json


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    from mlx_lm.convert import convert

    mx.set_default_device(mx.gpu)
    records = json.loads((STUDY / "docs/model_repository_audit.json").read_text())
    aliases = ["qwen", "llama", "mistral", "gemma"]
    parameters = [8, 8, 7, 12]
    manifest = {}
    for alias, params, record in zip(aliases, parameters, records):
        target = ROOT / "models/mlx_v2" / alias
        print("DOWNLOAD", alias, record["repo"], flush=True)
        if not all(
            (target / f["name"]).exists()
            for f in record["files"]
            if f["name"] != ".gitattributes"
        ):
            snapshot_download(
                record["repo"],
                revision=record["revision"],
                local_dir=target,
                allow_patterns=[
                    "*.json",
                    "*.model",
                    "*.safetensors",
                    "*.jinja",
                    "*.txt",
                    "README.md",
                    "LICENSE*",
                ],
            )
        hashes = {
            str(p.relative_to(target)): sha(p) for p in target.iterdir() if p.is_file()
        }
        for f in record["files"]:
            if f["sha256"] and f["name"] in hashes:
                assert hashes[f["name"]] == f["sha256"]
        config = json.loads((target / "config.json").read_text())
        manifest[alias] = {
            "repo": record["repo"],
            "revision": record["revision"],
            "path": str(target),
            "parameters_billion": params,
            "license": record["card"].get("license"),
            "quantization": config.get(
                "quantization", config.get("quantization_config")
            ),
            "hashes": hashes,
            "lineage": record["card"].get("base_model"),
            "model_type": config["model_type"],
        }
        write_json(STUDY / "configs/models.json", manifest)
    official = json.loads((STUDY / "docs/deepseek_official_audit.json").read_text())
    source = ROOT / "models/mlx_v2/deepseek_original"
    print("DOWNLOAD original DeepSeek-LLM-7B-Chat", flush=True)
    if not all(
        (source / f["name"]).exists()
        for f in official["files"]
        if f["name"] != ".gitattributes"
    ):
        snapshot_download(
            official["repo"],
            revision=official["revision"],
            local_dir=source,
            allow_patterns=["*.bin", "*.json", "README.md", "LICENSE*"],
        )
    for f in official["files"]:
        if f["sha256"]:
            assert sha(source / f["name"]) == f["sha256"]
    intermediate = ROOT / "models/mlx_v2/deepseek_safetensors"
    intermediate.mkdir(exist_ok=True, parents=True)
    for p in source.glob("*.json"):
        if "pytorch_model" not in p.name:
            shutil.copy2(p, intermediate / p.name)
    import torch
    from safetensors.torch import save_file

    for p in sorted(source.glob("*.bin")):
        out = intermediate / (p.stem.replace("pytorch_model", "model") + ".safetensors")
        if not out.exists():
            print("LOSSLESS tensor-container conversion", p.name, flush=True)
            weights = torch.load(p, map_location="cpu", weights_only=True)
            temporary = out.with_suffix(".safetensors.partial")
            save_file({k: v.contiguous() for k, v in weights.items()}, str(temporary))
            temporary.replace(out)
            del weights
    target = ROOT / "models/mlx_v2/deepseek"
    if not (target / "config.json").exists():
        print("MLX quantization: original DeepSeek, affine 4-bit/group64", flush=True)
        convert(
            hf_path=str(intermediate),
            mlx_path=str(target),
            quantize=True,
            q_bits=4,
            q_group_size=64,
            dtype="float16",
        )
    config = json.loads((target / "config.json").read_text())
    manifest["deepseek"] = {
        "repo": official["repo"],
        "revision": official["revision"],
        "path": str(target),
        "parameters_billion": 7,
        "license": "DeepSeek model license",
        "lineage": "Original DeepSeek-LLM; not Qwen distillation",
        "conversion": "Official bf16 PyTorch shards -> lossless safetensors -> mlx_lm.convert float16/affine4 group64; float16 matches Apple GPU-compatible activation/scales",
        "quantization": config.get("quantization", config.get("quantization_config")),
        "model_type": config["model_type"],
        "hashes": {p.name: sha(p) for p in target.iterdir() if p.is_file()},
    }
    write_json(STUDY / "configs/models.json", manifest)
    from collections import Counter
    from safetensors import safe_open

    tensor_storage = {}
    for alias, model_record in manifest.items():
        counts = Counter()
        for checkpoint in Path(model_record["path"]).glob("*.safetensors"):
            with safe_open(checkpoint, framework="np") as checkpoint_file:
                counts.update(
                    checkpoint_file.get_slice(k).get_dtype()
                    for k in checkpoint_file.keys()
                )
        tensor_storage[alias] = {
            "tensor_counts_by_storage_dtype": dict(counts),
            "meaning": "Counts of tensors, not parameter counts. Four-bit packed weights coexist with floating scales/norms; config torch_dtype may differ from actual stored tensor dtype.",
        }
    write_json(STUDY / "docs/tensor_storage_audit.json", tensor_storage)
    print("ALL FIVE checkpoints prepared; smoke inference is separate", flush=True)


if __name__ == "__main__":
    main()
