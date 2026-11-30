"""Pinned public checkpoint transfers with resumable, bounded byte ranges."""

import hashlib, json, math, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
records = json.loads((S / "docs/model_repository_audit.json").read_text())
tasks = list(zip(["qwen", "llama", "mistral", "gemma"], records))
tasks.append(
    (
        "deepseek_original",
        json.loads((S / "docs/deepseek_official_audit.json").read_text()),
    )
)
CHUNK = 32 * 1024**2


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def download_piece(url, target, start, end, total):
    length = end - start + 1
    if target.exists() and target.stat().st_size == length:
        return
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "CS388-local-research/2",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                if start != 0 or end + 1 != total:
                    assert response.status == 206 and response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {start}-{end}/"), (
                        "Server did not honor byte range"
                    )
                temporary = target.with_suffix(".partial")
                with temporary.open("wb") as out:
                    remaining = length
                    while remaining:
                        data = response.read(min(1024**2, remaining))
                        if not data:
                            raise IOError("Truncated download")
                        out.write(data)
                        remaining -= len(data)
                    out.flush()
                    os.fsync(out.fileno())
            temporary.replace(target)
            return
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(30, 2**attempt))


def download_file(alias, record, directory, meta):
    name = meta["name"]
    if name == ".gitattributes":
        return
    target = directory / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if (
        target.exists()
        and target.stat().st_size == meta["bytes"]
        and (not meta["sha256"] or sha(target) == meta["sha256"])
    ):
        return
    if target.exists():
        raise ValueError(f"Refusing to overwrite existing mismatched file: {target}")
    url = f"https://huggingface.co/{record['repo']}/resolve/{record['revision']}/{name}"
    total = meta["bytes"]
    parts = directory / ".range_parts" / name
    parts.mkdir(parents=True, exist_ok=True)
    count = math.ceil(total / CHUNK)
    print("RANGE START", alias, name, total, "chunks", count, flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [
            pool.submit(
                download_piece,
                url,
                parts / f"{i:05d}.part",
                i * CHUNK,
                min(total, (i + 1) * CHUNK) - 1,
                total,
            )
            for i in range(count)
        ]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 8 == 0 or completed == count:
                print("RANGE PROGRESS", alias, name, completed, count, flush=True)
    assembled = directory / (name + ".assembled")
    with assembled.open("wb") as out:
        for i in range(count):
            with (parts / f"{i:05d}.part").open("rb") as f:
                for b in iter(lambda: f.read(8 * 1024**2), b""):
                    out.write(b)
        out.flush()
        os.fsync(out.fileno())
    assert assembled.stat().st_size == total
    if meta["sha256"]:
        assert sha(assembled) == meta["sha256"], "Whole-file SHA-256 mismatch"
    assembled.replace(target)
    print("RANGE COMPLETE verified", alias, name, flush=True)


def main():
    for alias, record in tasks:
        directory = R / "models/mlx_v2" / alias
        directory.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as files:
            pending = [
                files.submit(download_file, alias, record, directory, meta)
                for meta in record["files"]
            ]
            for result in as_completed(pending):
                result.result()
    print("ALL PINNED PUBLIC FILES PRESENT", flush=True)


if __name__ == "__main__":
    main()
