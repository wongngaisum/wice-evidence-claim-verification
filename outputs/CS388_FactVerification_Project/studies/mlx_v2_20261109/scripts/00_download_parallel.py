"""Independent public downloads; model loading/inference remain sequential."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import snapshot_download

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
records = json.loads((S / "docs/model_repository_audit.json").read_text())
tasks = list(zip(["llama", "mistral", "gemma"], records[1:]))
tasks.append(
    (
        "deepseek_original",
        json.loads((S / "docs/deepseek_official_audit.json").read_text()),
    )
)


def download(task):
    name, r = task
    print("START", name, flush=True)
    snapshot_download(
        r["repo"],
        revision=r["revision"],
        local_dir=R / "models/mlx_v2" / name,
        max_workers=2,
        allow_patterns=[
            "*.json",
            "*.model",
            "*.safetensors",
            "*.jinja",
            "*.txt",
            "README.md",
            "LICENSE*",
        ]
        + (["*.bin"] if name == "deepseek_original" else []),
    )
    print("COMPLETE", name, flush=True)


with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download, tasks))
