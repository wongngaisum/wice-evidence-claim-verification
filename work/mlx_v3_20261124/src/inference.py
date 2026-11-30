"""Local quantized inference with schema constraints and content-addressed cache."""

import gc, json, time, resource
import psutil
from .common import ROOT, digest, write_json

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["supported", "partially_supported", "not_supported"],
        },
        "evidence_ids": {"type": "array", "items": {"type": "integer"}},
        "justification": {"type": "string"},
    },
    "required": ["verdict", "evidence_ids", "justification"],
    "additionalProperties": False,
}
DECOMP_SCHEMA = {
    "type": "object",
    "properties": {
        "subclaims": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                    "source_span": {"type": "string"},
                    "entities_resolved": {"type": "boolean"},
                    "logical_relation": {
                        "type": "string",
                        "enum": [
                            "SINGLE",
                            "CONJUNCTION",
                            "DISJUNCTION",
                            "CONDITIONAL",
                            "TEMPORAL",
                            "CAUSAL",
                        ],
                    },
                },
                "required": [
                    "id",
                    "text",
                    "source_span",
                    "entities_resolved",
                    "logical_relation",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["subclaims"],
    "additionalProperties": False,
}


class LocalModel:
    def __init__(self, alias: str, n_ctx: int = 4096, threads: int = 8):
        from llama_cpp import Llama

        self.alias = alias
        self.manifest = json.loads((ROOT / "models/manifest.json").read_text())[alias]
        files = list((ROOT / "models").glob(alias + "-*.gguf"))
        if len(files) != 1:
            raise RuntimeError(f"Expected exactly one checkpoint for {alias}: {files}")
        start = time.perf_counter()
        self.llm = Llama(
            model_path=str(files[0]),
            n_ctx=n_ctx,
            n_batch=512,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=0,
            seed=42,
            verbose=False,
            flash_attn=False,
        )
        self.load_seconds = time.perf_counter() - start
        self.settings = {
            "n_ctx": n_ctx,
            "threads": threads,
            "temperature": 0,
            "seed": 42,
            "backend": "llama.cpp CPU Accelerate",
            "template_version": "manual-v2-explicit-special-token-ids",
        }

    def render(self, text: str, thinking: bool = False) -> tuple[str, list[str]]:
        if self.alias == "qwen":
            return "<|im_start|>user\n" + text + (
                "\n/think" if thinking else "\n/no_think"
            ) + "<|im_end|>\n<|im_start|>assistant\n" + (
                "" if thinking else "<think>\n\n</think>\n\n"
            ), ["<|im_end|>"]
        if self.alias == "llama":
            return (
                "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                + text
                + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                ["<|eot_id|>"],
            )
        return (
            "<bos><start_of_turn>user\n"
            + text
            + "<end_of_turn>\n<start_of_turn>model\n",
            ["<end_of_turn>"],
        )

    def generate(
        self,
        text: str,
        schema: dict = VERDICT_SCHEMA,
        max_tokens: int = 160,
        thinking: bool = False,
    ) -> dict:
        from llama_cpp import LlamaGrammar

        prompt, stop = self.render(text, thinking)
        cfg = {
            "model": self.manifest,
            "settings": self.settings,
            "prompt": prompt,
            "schema": schema,
            "max_tokens": max_tokens,
            "thinking": thinking,
        }
        key = digest(cfg)
        path = ROOT / "results/raw/cache" / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text()) | {"cache_hit": True}
        prompt_ids = self.llm.tokenize(prompt.encode(), add_bos=False, special=True)
        input_tokens = len(prompt_ids)
        attempts = []
        total_time = 0.0
        total_out = 0
        total_cpu = 0.0
        process = psutil.Process()
        grammar = LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)
        for retry in range(2):
            cpu_start = process.cpu_times()
            start = time.perf_counter()
            try:
                result = self.llm.create_completion(
                    prompt=prompt_ids,
                    max_tokens=max_tokens * (retry + 1),
                    temperature=0,
                    seed=42,
                    stop=stop,
                    grammar=grammar,
                    echo=False,
                )
            except (ValueError, RuntimeError) as exc:
                elapsed = time.perf_counter() - start
                cpu_end = process.cpu_times()
                total_cpu += (
                    cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system
                )
                failure = {
                    "key": key,
                    "config": cfg,
                    "parsed": None,
                    "attempts": attempts
                    + [
                        {
                            "raw": None,
                            "elapsed_seconds": elapsed,
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                            "finish_reason": "runtime_error",
                            "parse_error": str(exc),
                        }
                    ],
                    "input_tokens": input_tokens * len(attempts),
                    "output_tokens": total_out,
                    "inference_seconds": total_time + elapsed,
                    "cpu_seconds": total_cpu,
                    "calls": len(attempts) + 1,
                    "parse_error": "runtime_error: " + str(exc),
                    "rss_bytes": psutil.Process().memory_info().rss,
                    "peak_rss_bytes": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                    "cache_hit": False,
                }
                write_json(path, failure)
                return failure
            elapsed = time.perf_counter() - start
            cpu_end = process.cpu_times()
            cpu_delta = (
                cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system
            )
            total_cpu += cpu_delta
            raw = result["choices"][0]["text"]
            total_time += elapsed
            total_out += result["usage"]["completion_tokens"]
            try:
                parsed = json.loads(raw)
                if schema == VERDICT_SCHEMA and (
                    parsed.get("verdict")
                    not in ["supported", "partially_supported", "not_supported"]
                    or not isinstance(parsed.get("evidence_ids"), list)
                ):
                    raise ValueError("invalid verdict schema")
                error = None
            except (json.JSONDecodeError, ValueError) as e:
                parsed = None
                error = str(e)
            attempts.append(
                {
                    "raw": raw,
                    "elapsed_seconds": elapsed,
                    "cpu_seconds": cpu_delta,
                    "usage": result["usage"],
                    "finish_reason": result["choices"][0]["finish_reason"],
                    "parse_error": error,
                }
            )
            # Preserve each attempt before any retry.
            write_json(
                path,
                {
                    "key": key,
                    "config": cfg,
                    "parsed": parsed,
                    "attempts": attempts,
                    "input_tokens": input_tokens * len(attempts),
                    "output_tokens": total_out,
                    "inference_seconds": total_time,
                    "cpu_seconds": total_cpu,
                    "mean_cpu_percent_single_core_units": 100 * total_cpu / total_time
                    if total_time
                    else None,
                    "end_to_end_output_tokens_per_second": total_out / total_time
                    if total_time
                    else None,
                    "system_available_memory_bytes": psutil.virtual_memory().available,
                    "calls": len(attempts),
                    "parse_error": error,
                    "rss_bytes": psutil.Process().memory_info().rss,
                    "peak_rss_bytes": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                    "cache_hit": False,
                },
            )
            if parsed is not None:
                break
        return json.loads(path.read_text())

    def close(self):
        self.llm.close()
        gc.collect()
