"""Native MLX inference, strict public-output validation and immediate response caching."""

import gc
import importlib.metadata
import json
import re
import sys
import time
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
from src.common import digest, write_json, append


def parse_output(raw, schema, evidence_ids=None, condition=None):
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    obj = json.loads(text)
    import jsonschema

    jsonschema.validate(obj, schema)
    if evidence_ids is not None:
        allowed = set(evidence_ids)
        cited = obj["evidence_ids"] + [
            i for a in obj["audit"] for i in a["evidence_ids"]
        ]
        if not set(cited) <= allowed:
            raise ValueError("Cited evidence IDs not in presented input")
    return obj


def adherence(obj, condition):
    if not obj:
        return ["invalid structured output"]
    issues = []
    if condition in ["A1", "A2", "closed"] and obj["audit"]:
        issues.append("unrequested audit")
    if condition in ["A1", "A2", "A3", "closed"] and obj["rationale"]:
        issues.append("unrequested rationale")
    if condition in ["A3", "A4"] and not obj["audit"]:
        issues.append("missing requested audit")
    if condition == "A4" and not obj["rationale"].strip():
        issues.append("missing requested rationale")
    if len(obj["rationale"].split()) > 35:
        issues.append("rationale exceeds35 words")
    return issues


class Model:
    def __init__(self, alias):
        import mlx.core as mx
        from mlx_lm import load

        mx.set_default_device(mx.gpu)
        mx.reset_peak_memory()
        self.mx = mx
        self.alias = alias
        self.manifest = json.loads((STUDY / "configs/models.json").read_text())[alias]
        model_path = Path(self.manifest["path"])
        self.model, self.tokenizer = load(
            str(model_path if model_path.is_absolute() else ROOT / model_path)
        )
        self.settings = json.loads((STUDY / "configs/protocol.json").read_text())[
            "generation"
        ]
        self.versions = {
            k: importlib.metadata.version(k)
            for k in ["mlx", "mlx-lm", "transformers", "tokenizers"]
        }
        if self.tokenizer.chat_template is None:
            raise ValueError(f"No verified chat template: {alias}")
        template = self.tokenizer.chat_template
        write_json(
            STUDY / f"docs/tokenizer_{alias}.json",
            {
                "model": self.manifest,
                "versions": self.versions,
                "chat_template": template,
                "bos_token": self.tokenizer.bos_token,
                "eos_token": self.tokenizer.eos_token,
                "eos_token_ids": list(self.tokenizer.eos_token_ids),
                "user_only_messages": True,
                "enable_thinking": False if alias == "qwen" else "not applicable",
                "device": str(mx.default_device()),
            },
        )

    def render(self, messages):
        kwargs = {"enable_thinking": False} if self.alias == "qwen" else {}
        tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **kwargs
        )
        if hasattr(tokens, "tolist"):
            tokens = tokens.tolist()
        return tokens

    def call(self, body, schema, evidence_ids=None, condition=None, max_tokens=None):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        maximum = max_tokens or self.settings["max_output_tokens"]
        config = {
            "model": self.manifest,
            "versions": self.versions,
            "settings": self.settings,
            "body": body,
            "schema": schema,
            "condition": condition,
            "max_tokens": maximum,
            "backend": "MLX GPU",
        }
        key = digest(config)
        path = STUDY / f"results/cache/{key}.json"
        previous = json.loads(path.read_text()) if path.exists() else None
        if previous and (
            previous["parse_error"] is None
            or len(previous["attempts"]) >= 1 + self.settings["retries"]
            or previous.get("repair_skipped_reason")
        ):
            return previous | {"cache_hit": True, "new_model_calls": 0}
        messages = [{"role": "user", "content": body}]
        attempts = previous["attempts"] if previous else []
        parsed = None
        prior_calls = len(attempts)
        if attempts:
            messages = [
                {"role": "user", "content": body},
                {"role": "assistant", "content": attempts[-1]["raw"]},
                {
                    "role": "user",
                    "content": "Invalid structured output: "
                    + attempts[-1]["parse_error"][:250]
                    + ". Return only corrected JSON matching this exact schema: "
                    + json.dumps(schema, separators=(",", ":"))
                    + ". Every required key must be present. No prose outside JSON; cite only supplied IDs.",
                },
            ]
        for attempt in range(prior_calls, 1 + self.settings["retries"]):
            tokens = self.render(messages)
            if len(tokens) > self.settings["max_input_tokens"]:
                # Repair may include a failed response; preserve the common original input.
                if attempt:
                    messages = [
                        {
                            "role": "user",
                            "content": body
                            + "\nYour previous output was invalid. Return exactly the requested JSON schema, with no other text.",
                        }
                    ]
                    tokens = self.render(messages)
                if len(tokens) > self.settings["max_input_tokens"]:
                    if attempt and attempts:
                        result = previous or {
                            "key": key,
                            "config": config,
                            "attempts": attempts,
                            "parsed": None,
                            "parse_error": attempts[-1]["parse_error"],
                            "input_tokens": sum(x["input_tokens"] for x in attempts),
                            "output_tokens": sum(x["output_tokens"] for x in attempts),
                            "model_calls": len(attempts),
                        }
                        result["repair_skipped_reason"] = (
                            "No room for repair feedback under the predeclared input budget"
                        )
                        write_json(path, result)
                        return result | {
                            "new_model_calls": len(attempts) - prior_calls,
                            "cache_hit": len(attempts) == prior_calls,
                        }
                    raise ValueError("Prompt exceeds declared input budget")
            self.mx.random.seed(self.settings["seed"])
            raw = ""
            last = None
            t = time.perf_counter()
            runtime_error = None
            try:
                for response in stream_generate(
                    self.model,
                    self.tokenizer,
                    prompt=tokens,
                    max_tokens=maximum,
                    sampler=make_sampler(temp=self.settings["temperature"]),
                    prefill_step_size=512,
                ):
                    raw += response.text
                    last = response
            except Exception as exc:
                runtime_error = f"{type(exc).__name__}: {exc}"
            error = runtime_error
            if error is None:
                try:
                    parsed = parse_output(raw, schema, evidence_ids, condition)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            output_count = (
                last.generation_tokens
                if last is not None
                else len(self.tokenizer.encode(raw, add_special_tokens=False))
            )
            attempts.append(
                {
                    "raw": raw,
                    "messages": messages.copy(),
                    "input_token_ids": tokens,
                    "input_tokens": len(tokens),
                    "output_tokens": output_count,
                    "parse_error": error,
                    "finish_reason": last.finish_reason if last else None,
                    "diagnostic_seconds": time.perf_counter() - t,
                    "device": str(self.mx.default_device()),
                }
            )
            result = {
                "key": key,
                "config": config,
                "attempts": attempts,
                "parsed": parsed,
                "parse_error": error,
                "input_tokens": sum(a["input_tokens"] for a in attempts),
                "output_tokens": sum(a["output_tokens"] for a in attempts),
                "model_calls": len(attempts),
                "cache_hit": False,
                "new_model_calls": len(attempts) - prior_calls,
            }
            write_json(
                path, result
            )  # persists every actual inference request, including failed attempts
            if error is None:
                break
            messages = [
                {"role": "user", "content": body},
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "Invalid structured output: "
                    + error[:250]
                    + ". Return only corrected JSON matching this exact schema: "
                    + json.dumps(schema, separators=(",", ":"))
                    + ". Every required key must be present. No prose outside JSON; cite only supplied IDs.",
                },
            ]
        return result

    def close(self):
        append(
            STUDY / "results/processed/model_resources.jsonl",
            {
                "model": self.alias,
                "repo": self.manifest["repo"],
                "device": str(self.mx.default_device()),
                "peak_gpu_bytes": self.mx.get_peak_memory(),
                "active_gpu_bytes_before_unload": self.mx.get_active_memory(),
                "scope": "one sequential model lifetime; cached smoke responses may require no generation",
            },
        )
        del self.model, self.tokenizer
        gc.collect()
        self.mx.clear_cache()

    def batch(self, tasks):
        """Independent native batches; persist every completion before any repair."""
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_sampler

        pending = []
        answers = [None] * len(tasks)
        for index, task in enumerate(tasks):
            maximum = task.get("max_tokens", self.settings["max_output_tokens"])
            config = {
                "model": self.manifest,
                "versions": self.versions,
                "settings": self.settings,
                "body": task["body"],
                "schema": task["schema"],
                "condition": task.get("condition"),
                "max_tokens": maximum,
                "backend": "MLX GPU",
            }
            key = digest(config)
            path = STUDY / f"results/cache/{key}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["parse_error"] is None or len(saved["attempts"]) >= 2:
                    answers[index] = saved | {"cache_hit": True, "new_model_calls": 0}
                    continue
                answers[index] = self.call(**task)
                continue
            messages = [{"role": "user", "content": task["body"]}]
            ids = self.render(messages)
            if len(ids) > self.settings["max_input_tokens"]:
                raise ValueError("Batched input budget exceeded")
            pending.append((index, task, config, key, path, messages, ids, maximum))
        if not pending:
            return answers
        self.mx.random.seed(self.settings["seed"])
        start = time.perf_counter()
        gen = BatchGenerator(
            self.model,
            sampler=make_sampler(temp=self.settings["temperature"]),
            stop_tokens=[[i] for i in self.tokenizer.eos_token_ids],
            completion_batch_size=self.settings["max_batch_size"],
            prefill_batch_size=min(8, self.settings["max_batch_size"]),
            prefill_step_size=512,
        )
        uids = gen.insert([p[6] for p in pending], [p[7] for p in pending])
        mapping = dict(zip(uids, pending))
        tokens = {u: [] for u in uids}
        group = digest([p[3] for p in pending])
        finished = set()

        def persist(uid, finish, error=None):
            index, task, config, key, path, messages, ids, maximum = mapping[uid]
            raw = self.tokenizer.decode(tokens[uid])
            parsed = None
            if error is None:
                try:
                    parsed = parse_output(
                        raw,
                        task["schema"],
                        task.get("evidence_ids"),
                        task.get("condition"),
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            attempt = {
                "raw": raw,
                "messages": messages,
                "input_token_ids": ids,
                "generated_content_token_ids": tokens[uid],
                "input_tokens": len(ids),
                "output_tokens": len(tokens[uid]) + (finish == "stop"),
                "parse_error": error,
                "finish_reason": finish,
                "batch_id": group,
                "batch_size": len(pending),
                "diagnostic_seconds": time.perf_counter() - start,
                "device": str(self.mx.default_device()),
            }
            result = {
                "key": key,
                "config": config,
                "attempts": [attempt],
                "parsed": parsed,
                "parse_error": error,
                "input_tokens": len(ids),
                "output_tokens": attempt["output_tokens"],
                "model_calls": 1,
                "new_model_calls": 1,
                "cache_hit": False,
            }
            write_json(path, result)
            answers[index] = result
            finished.add(uid)

        try:
            while responses := gen.next_generated():
                for response in responses:
                    if response.finish_reason != "stop":
                        tokens[response.uid].append(response.token)
                    if response.finish_reason is not None:
                        persist(response.uid, response.finish_reason)
        except Exception as exc:
            for uid in uids:
                if uid not in finished:
                    persist(uid, "runtime_error", f"{type(exc).__name__}: {exc}")
        finally:
            gen.close()
        for index, task, *_ in pending:
            if answers[index]["parse_error"] is not None:
                repaired = self.call(**task)
                repaired["new_model_calls"] += 1
                answers[index] = repaired
        return answers


def make_body(row, evidence, condition):
    prompt = (STUDY / f"prompts/{condition}.txt").read_text()
    return (
        prompt
        + "\nCLAIM:\n"
        + row["claim"]
        + "\nEVIDENCE:\n"
        + (
            "\n".join(f"[{i}] {text}" for i, text in evidence)
            if evidence
            else "[No external evidence supplied]"
        )
        + "\nOUTPUT CONTRACT: Return only a JSON object containing all four keys: verdict, evidence_ids, audit, rationale. No text before or after JSON. Use only supplied integer evidence IDs. "
        + (
            'Keep audit=[] and rationale="".'
            if condition in ["A1", "A2", "closed"]
            else "Every audit entry must contain component, status, evidence_ids; use [] when no sentence supports the component. "
            + (
                'Keep rationale="".'
                if condition == "A3"
                else "Limit rationale to35 words."
            )
        )
    )


def decomp_schema():
    return {
        "type": "object",
        "required": ["subclaims"],
        "additionalProperties": False,
        "properties": {
            "subclaims": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "required": ["id", "text", "source_span", "logical_relation"],
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string", "minLength": 3},
                        "source_span": {"type": "string", "minLength": 1},
                        "logical_relation": {
                            "enum": [
                                "SINGLE",
                                "CONJUNCTION",
                                "CONDITIONAL",
                                "DISJUNCTION",
                                "TEMPORAL",
                                "CAUSAL",
                                "ATTRIBUTION",
                            ]
                        },
                    },
                },
            }
        },
    }
