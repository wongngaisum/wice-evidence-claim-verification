"""Offline scoring from the package root."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "outputs/CS388_FactVerification_Project/studies/mlx_v2_20261109"
API = ROOT / "work/mlx_v3_20261124/studies/mlx_v3_20261124"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["scores"])
    parser.parse_args()
    runs = [
        (LOCAL / "scripts/05_analyze.py", ["--final"]),
        (API / "scripts/12_summarize_all_conditions.py", []),
        (API / "scripts/17_evaluate_confirmation.py", []),
        (API / "scripts/19_evaluate_thinking_off.py", []),
        (API / "scripts/21_evaluate_closed_book.py", []),
        (API / "scripts/22_summarize_parent_token_usage.py", []),
    ]
    for script, flags in runs:
        subprocess.run([sys.executable, str(script), *flags], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()