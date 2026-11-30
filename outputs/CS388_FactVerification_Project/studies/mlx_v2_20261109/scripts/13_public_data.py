"""Fetch only pinned public Train/Dev sources and pinned local embedding checkpoint."""

import hashlib, json, urllib.request
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]


def main():
    from huggingface_hub import snapshot_download

    revision = (R / "data/raw/repository_revision.txt").read_text().strip()
    for subset in ["claim", "subclaim"]:
        for split in ["train", "dev"]:
            p = R / f"data/raw/{subset}_{split}.jsonl"
            if not p.exists():
                url = f"https://raw.githubusercontent.com/ryokamoi/wice/{revision}/data/entailment_retrieval/{subset}/{split}.jsonl"
                with urllib.request.urlopen(url, timeout=60) as response:
                    content = response.read()
                for line in content.decode().splitlines():
                    json.loads(line)
                p.write_bytes(content)
            print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    embedding_revision = (R / "models/bge_revision.txt").read_text().strip()
    snapshot_download(
        "BAAI/bge-small-en-v1.5",
        revision=embedding_revision,
        local_dir=R / "models/bge",
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.safetensors",
            "1_Pooling/*.json",
            "README.md",
        ],
    )
    print(
        "Public sources ready. Retain the supplied frozen split manifest; do not regenerate a holdout from missing historical prompts."
    )


if __name__ == "__main__":
    main()
