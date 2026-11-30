"""Sequential GPU execution; all outputs resume and selection uses only Dev."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
R = S.parents[1]
sys.path.insert(0, str(S / "src"))
spec = importlib.util.spec_from_file_location("runner", S / "scripts/04_run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
from backend import Model


def command(script, *args):
    subprocess.run(
        [sys.executable, str(S / "scripts" / script), *args], cwd=R, check=True
    )


def main():
    if not (S / "configs/execution_lock.json").exists():
        command("03_smoke.py")
    for alias in ["qwen", "llama", "mistral", "deepseek", "gemma"]:
        model = Model(alias)
        for condition in ["A1", "A2", "A3", "A4"]:
            runner.verify(alias, condition, model=model)
        if alias == "qwen":
            runner.decompose("dev", model)
        model.close()
    command("05_analyze.py", "--select")
    selected = json.loads((S / "configs/selection_lock.json").read_text())
    condition = selected["common_condition"]
    best = selected["best_individual"]
    for alias in ["qwen", "llama", "mistral", "deepseek", "gemma"]:
        model = Model(alias)
        runner.verify(alias, condition, "confirmation", model=model)
        if alias == "qwen":
            runner.decompose("confirmation", model)
        model.close()
    for split in ["dev", "confirmation"]:
        runner.retrieve_decomposed(split)
        model = Model(best)
        runner.verify(best, condition, split, "D2", model)
        runner.verify(best, "closed", split, model=model)
        model.close()
    command("05_analyze.py", "--final")
    print(
        "All predeclared MLX inference and quantitative analyses complete", flush=True
    )


if __name__ == "__main__":
    main()
