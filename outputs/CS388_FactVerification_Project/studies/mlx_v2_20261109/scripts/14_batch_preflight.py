"""Resource preflight on the six excluded Train examples only; no accuracy selection."""

import json, sys, time
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(S / "src"))
from src.common import read_jsonl, write_json
from backend import Model, make_body

m = Model("qwen")
rows = read_jsonl(S / "data/inputs_smoke.jsonl")
schema = json.loads((S / "configs/output_schema.json").read_text())
tasks = [
    {
        "body": make_body(r, [(int(k), v) for k, v in r["evidence_texts"].items()], c),
        "schema": schema,
        "evidence_ids": r["evidence_ids"],
        "condition": c,
    }
    for c in ["A1", "A2", "A3", "A4"]
    for r in rows
]
start = time.perf_counter()
saved = []
for offset in range(0, len(tasks), 16):
    outputs = m.batch(tasks[offset : offset + 16])
    saved += outputs
    print(
        "TRAIN RESOURCE PREFLIGHT",
        len(saved),
        len(tasks),
        "valid",
        sum(x["parsed"] is not None for x in saved),
        flush=True,
    )
result = {
    "scope": "Six excluded Train parents, all four conditions; no Dev/confirmation predictions",
    "max_batch_size": 16,
    "valid": sum(x["parsed"] is not None for x in saved),
    "n": len(saved),
    "output_tokens": sum(x["output_tokens"] for x in saved),
    "calls": sum(x["model_calls"] for x in saved),
    "diagnostic_total_seconds": time.perf_counter() - start,
    "peak_gpu_bytes": m.mx.get_peak_memory(),
    "cache_keys": [x["key"] for x in saved],
}
write_json(S / "results/metrics/train_batch16_preflight.json", result)
print(
    json.dumps({k: v for k, v in result.items() if k != "cache_keys"}, indent=2),
    flush=True,
)
m.close()
