"""Keep the authorized study attached: verify downloads, then execute sequential GPU jobs."""

import json, subprocess, sys, time
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
records = json.loads((S / "docs/model_repository_audit.json").read_text())
tasks = list(zip(["qwen", "llama", "mistral", "gemma"], records)) + [
    (
        "deepseek_original",
        json.loads((S / "docs/deepseek_official_audit.json").read_text()),
    )
]
while True:
    missing = [
        f"{alias}/{f['name']}"
        for alias, r in tasks
        for f in r["files"]
        if f["name"] != ".gitattributes"
        and (
            not (R / "models/mlx_v2" / alias / f["name"]).exists()
            or (R / "models/mlx_v2" / alias / f["name"]).stat().st_size != f["bytes"]
        )
    ]
    if not missing:
        break
    print(
        "Waiting for pinned public files:",
        len(missing),
        "remaining; first:",
        missing[0],
        flush=True,
    )
    time.sleep(30)
for script in ["00_models.py", "03_smoke.py", "06_execute.py"]:
    print("EXECUTE", script, flush=True)
    subprocess.run([sys.executable, str(S / "scripts" / script)], cwd=R, check=True)
print("MODEL AND INFERENCE STUDY COMPLETE", flush=True)
