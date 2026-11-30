#!/usr/bin/env python3
"""Live check: hierarchical caps from protocol hierarchical_deepseek; records usage (optional API)."""

import json
import os
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S / "src"))
from openrouter_client import OpenRouterClient

SCHEMA = json.loads((S / "configs/schemas/child_verdict.json").read_text())


def main():
    if not os.environ.get("OPEN_ROUTER_API_KEY"):
        print("SKIP live verify: OPEN_ROUTER_API_KEY not set")
        return
    model = "deepseek/deepseek-v4.1-flash"
    client = OpenRouterClient(model)
    prompt = (
        "Classify subclaim relative to evidence.\n"
        "SUBCLAIM: Test claim.\nEVIDENCE:\n[0] Example evidence sentence."
    )
    resp = client.chat_json_hierarchical(prompt, SCHEMA)
    log = resp.get("hierarchical_call_log") or []
    report = {
        "model": model,
        "parsed_ok": resp.get("parsed") is not None,
        "attempt_count": resp.get("attempt_count"),
        "calls": [
            {
                "phase": x.get("phase"),
                "request_max_tokens": x["response"].get("request_max_tokens"),
                "reasoning_effort": x["response"].get("reasoning_effort"),
                "finish_reason": x["response"].get("finish_reason"),
                "usage": x["response"].get("usage"),
            }
            for x in log
        ],
    }
    out = S / "results/metrics/hierarchical_max_tokens_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()