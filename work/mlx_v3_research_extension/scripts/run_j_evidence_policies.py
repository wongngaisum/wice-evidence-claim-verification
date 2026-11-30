#!/usr/bin/env python3
"""Resume the separately cached evidence-aware J variants with one worker pool."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

STUDY = Path(__file__).resolve().parents[2]/"mlx_v3_20261124/studies/mlx_v3_20261124"
RUN = STUDY/"scripts/13_run_j_series.py"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    policies = ("union_child_citations","parent_top5","L3","L1","union_child_inputs_flat")
    parser.add_argument("--policies", choices=policies, nargs="+", default=policies)
    args=parser.parse_args()
    for policy in args.policies:
        for condition in ("J3","J6","J8"):
            cmd=[sys.executable,str(RUN),"--condition",condition,"--full-dev","--workers",str(args.workers),
                 "--judge-evidence",policy,"--skip-ungated-child-build"]
            path=STUDY/"results/raw"/f"{condition}_{policy}_openrouter_dev349_canonical.jsonl"
            subprocess.run(cmd+["--limit","1"],check=True)
            if not any(json.loads(line).get("parent_prediction") for line in path.open()):
                raise RuntimeError(f"No valid smoke verdict for {condition} {policy}")
            subprocess.run(cmd,check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name("evaluate_j_extensions.py"))],check=True)

if __name__=="__main__":
    main()
