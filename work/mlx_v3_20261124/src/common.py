"""Reproducible data access; no test inference before protocol freeze."""

from pathlib import Path
import hashlib, json, random, os, tempfile, time, warnings

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["supported", "partially_supported", "not_supported"]


def digest(x: object) -> str:
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load(subset: str = "claim", split: str = "dev") -> list[dict]:
    return [json.loads(l) for l in (ROOT / f"data/raw/{subset}_{split}.jsonl").open()]


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
    ) as stream:
        stream.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    os.replace(temporary, path)


def append(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path, recover_trailing: bool = False) -> list[dict]:
    if not path.exists():
        return []
    original = path.read_bytes()
    lines = original.splitlines()
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line.decode("utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if not recover_trailing or i != len(lines) - 1:
                raise ValueError(
                    f"Incomplete/corrupt JSONL line {i + 1}: {path}"
                ) from exc
            recovery = path.parent / "recovery"
            recovery.mkdir(exist_ok=True)
            backup = recovery / f"{path.name}.{time.time_ns()}.broken"
            backup.write_bytes(original)
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, prefix=".recover-", delete=False
            ) as stream:
                stream.write(b"\n".join(lines[:i]) + (b"\n" if i else b""))
                stream.flush()
                os.fsync(stream.fileno())
                temporary = Path(stream.name)
            os.replace(temporary, path)
            warnings.warn(
                f"Recovered interrupted final JSONL line; complete original preserved at {backup}"
            )
    return out


def sample(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    if n <= 0 or n >= len(rows):
        return rows
    # Proportional stratification, deterministic stable membership across conditions.
    rng = random.Random(seed)
    groups = [[r for r in rows if r["label"] == label] for label in LABELS]
    counts = [int(n * len(g) / len(rows)) for g in groups]
    for j in sorted(
        range(3), key=lambda j: n * len(groups[j]) / len(rows) - counts[j], reverse=True
    )[: n - sum(counts)]:
        counts[j] += 1
    result = []
    for group, count in zip(groups, counts):
        rng.shuffle(group)
        result.extend(group[:count])
    return sorted(result, key=lambda r: r["meta"]["id"])


def gold_sets(row: dict) -> list[set[int]]:
    return [set(s) for s in row["supporting_sentences"] if s]


def oracle_ids(row: dict) -> list[int] | None:
    if row["label"] == "not_supported":
        return None
    sets = gold_sets(row)
    return sorted(min(sets, key=lambda s: (len(s), sorted(s)))) if sets else None
