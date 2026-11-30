"""OpenRouter chat completions with strict JSON schema structured output."""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]


def _load_env_api_key() -> str:
    key = os.environ.get("OPEN_ROUTER_API_KEY", "").strip()
    if key:
        return key
    env_path = STUDY.parents[3] / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPEN_ROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPEN_ROUTER_API_KEY not set in environment or project .env")


def response_snapshot(resp: dict | None) -> dict | None:
    """JSON-safe copy without nested call logs (avoids circular refs on cache write)."""
    if resp is None:
        return None
    drop = {"hierarchical_call_log", "attempts", "attempt_count"}
    return {k: v for k, v in resp.items() if k not in drop}


def is_transient_truncation_failure(resp: dict | None) -> bool:
    if not resp:
        return False
    err = resp.get("validation_error") or ""
    return "empty message content" in err and "finish_reason=length" in err


def is_transient_parse_failure(resp: dict | None) -> bool:
    """Retryable when structured output missing due to JSON decode / schema content errors."""
    if not resp or resp.get("parsed") is not None:
        return False
    if is_transient_truncation_failure(resp):
        return False
    err = (resp.get("validation_error") or "").lower()
    if any(
        tok in err
        for tok in (
            "expecting",
            "delimiter",
            "unterminated",
            "json",
            "decode",
            "invalid",
        )
    ):
        return True
    return resp.get("finish_reason") == "error"


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class OpenRouterClient:
    def __init__(self, model_id: str, protocol_path: Path | None = None):
        self.model_id = model_id
        path = protocol_path or (STUDY / "configs/protocol.json")
        self.protocol = json.loads(path.read_text())
        self.generation = self.protocol["generation"]
        self.api_key = _load_env_api_key()

    def _request(self, body: dict) -> dict:
        timeout = int(self.generation.get("http_timeout_s", 180))
        max_tries = 1 + int(self.generation.get("http_retries", 3))
        backoff = float(self.generation.get("http_retry_backoff_s", 5))
        last_exc: Exception | None = None
        for attempt in range(max_tries):
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://local/cs388-wice-v3",
                    "X-Title": "CS388 WiCE v3",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body_txt = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 502, 503, 504) and attempt + 1 < max_tries:
                    time.sleep(backoff * (attempt + 1))
                    last_exc = ValueError(f"HTTP {exc.code}: {body_txt[:200]}")
                    continue
                raise ValueError(f"HTTP {exc.code}: {body_txt[:500]}") from exc
            except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
                last_exc = exc
                if attempt + 1 < max_tries:
                    time.sleep(backoff * (attempt + 1))
                    continue
                raise
        if last_exc:
            raise last_exc
        raise RuntimeError("request failed without exception")

    def _one_chat_json(
        self,
        messages: list[dict],
        schema: dict,
        schema_name: str,
        max_tokens: int,
        reasoning_effort: str | None = None,
    ) -> dict:
        body = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.generation.get("temperature", 0.0),
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
            "provider": {
                "require_parameters": True,
            },
        }
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
        t0 = time.time()
        try:
            payload = self._request(body)
            choice = payload["choices"][0]
            raw = choice["message"].get("content")
            usage = payload.get("usage") or {}
            if not raw:
                rtok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                raise ValueError(
                    "empty message content "
                    f"(finish_reason={choice.get('finish_reason')}, "
                    f"reasoning_tokens={rtok})"
                )
            parsed = json.loads(_strip_fences(raw))
            return {
                "parsed": parsed,
                "raw": raw,
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "provider": payload.get("provider"),
                "endpoint_id": payload.get("id"),
                "model": payload.get("model", self.model_id),
                "latency_s": round(time.time() - t0, 3),
                "validation_error": None,
                "request_max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
                "request_body_keys": sorted(body.keys()),
            }
        except (ValueError, json.JSONDecodeError, KeyError, TimeoutError, OSError) as exc:
            return {
                "parsed": None,
                "raw": None,
                "finish_reason": "error",
                "usage": {},
                "provider": None,
                "endpoint_id": None,
                "model": self.model_id,
                "latency_s": round(time.time() - t0, 3),
                "validation_error": str(exc),
                "request_max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
                "request_body_keys": sorted(body.keys()),
            }

    def chat_json(
        self,
        messages: list[dict],
        schema: dict,
        schema_name: str = "response",
        max_tokens: int | None = None,
    ) -> dict:
        """Single completion with strict json_schema response_format."""
        default_cap = self.generation.get("max_output_tokens_openrouter") or self.generation.get(
            "max_output_tokens", 512
        )
        if max_tokens is None and "deepseek" in self.model_id:
            max_tokens = int(default_cap)
        cap = int(max_tokens or self.generation.get("max_output_tokens", 512))
        attempts = []
        retries = int(self.generation.get("retries", 0))
        last = None
        for attempt in range(1 + retries):
            last = self._one_chat_json(messages, schema, schema_name, cap)
            attempts.append({"ok": last.get("parsed") is not None, "attempt": attempt, **last})
            if last.get("parsed") is not None:
                last["attempts"] = attempts
                return last
        last = last or {}
        last["attempts"] = attempts
        return last

    def chat_json_hierarchical(
        self,
        prompt: str,
        schema: dict,
        schema_name: str = "child_verdict",
    ) -> dict:
        """Hierarchical child calls: optional truncation retry with higher cap."""
        hc = self.generation.get("hierarchical_deepseek") or {}
        initial = int(hc.get("initial_max_tokens", 16384))
        retry_cap = int(hc.get("truncation_retry_max_tokens", 32768))
        messages = [{"role": "user", "content": prompt}]
        call_log = []
        # No reasoning.effort on hierarchical calls (protocol hierarchical_deepseek.reasoning_effort).
        resp = self._one_chat_json(messages, schema, schema_name, initial, reasoning_effort=None)
        call_log.append({"phase": "initial", "response": response_snapshot(resp)})
        if resp.get("parsed") is not None:
            out = response_snapshot(resp) or {}
            out["hierarchical_call_log"] = call_log
            out["attempt_count"] = 1
            return out
        if is_transient_truncation_failure(resp):
            resp2 = self._one_chat_json(
                messages,
                schema,
                schema_name,
                retry_cap,
                reasoning_effort=None,
            )
            call_log.append({"phase": "truncation_retry", "response": response_snapshot(resp2)})
            out = response_snapshot(resp2) or {}
            out["hierarchical_call_log"] = call_log
            out["attempt_count"] = len(call_log)
            return out
        out = response_snapshot(resp) or {}
        out["hierarchical_call_log"] = call_log
        out["attempt_count"] = len(call_log)
        return out

    def chat_json_parent(
        self,
        prompt: str,
        schema: dict,
        schema_name: str = "parent_verdict",
    ) -> dict:
        """Parent P*/L* calls: truncation retry + JSON parse retries."""
        pc = self.generation.get("parent_deepseek") or self.generation.get("hierarchical_deepseek") or {}
        initial = int(pc.get("initial_max_tokens", 16384))
        retry_cap = int(pc.get("truncation_retry_max_tokens", 32768))
        parse_retries = int(pc.get("parse_retries", 2))
        messages = [{"role": "user", "content": prompt}]
        call_log: list[dict] = []

        def finish(resp: dict) -> dict:
            out = response_snapshot(resp) or {}
            out["parent_call_log"] = call_log
            out["attempt_count"] = len(call_log)
            return out

        resp = self._one_chat_json(messages, schema, schema_name, initial, reasoning_effort=None)
        call_log.append({"phase": "initial", "response": response_snapshot(resp)})
        if resp.get("parsed") is not None:
            return finish(resp)

        if is_transient_truncation_failure(resp):
            resp = self._one_chat_json(
                messages,
                schema,
                schema_name,
                retry_cap,
                reasoning_effort=None,
            )
            call_log.append({"phase": "truncation_retry", "response": response_snapshot(resp)})
            if resp.get("parsed") is not None:
                return finish(resp)

        for n in range(parse_retries):
            if resp.get("parsed") is not None:
                break
            if not is_transient_parse_failure(resp):
                break
            resp = self._one_chat_json(
                messages,
                schema,
                schema_name,
                retry_cap,
                reasoning_effort=None,
            )
            call_log.append({"phase": f"parse_retry_{n + 1}", "response": response_snapshot(resp)})

        return finish(resp)


def validate_citations(parsed: dict, allowed_ids: set[int], id_field: str = "evidence_ids") -> None:
    cited = set(parsed.get(id_field) or [])
    for item in parsed.get("audit") or []:
        cited.update(item.get("evidence_ids") or [])
    if not cited <= allowed_ids:
        raise ValueError(f"cited evidence {cited - allowed_ids} not in presented set {allowed_ids}")