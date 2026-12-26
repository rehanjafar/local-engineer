from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib import error, request

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
PREFERRED = (
    "qwen3.5:9b",
    "mimo-v2.6:9b",
    "mimo-v2.6:latest",
    "qwen3.5:4b",
    "qwen2.5-coder:7b",
    "qwen3.5:2b",
    "qwen2.5-coder:1.5b",
)
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SEED = 42
DEFAULT_NUM_CTX = 8192
DEFAULT_NUM_PREDICT = 3072
DEFAULT_TIMEOUT = 180.0

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GenerationResult:
    data: dict[str, Any]
    model: str
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    prompt_eval_duration_ns: int | None = None
    eval_duration_ns: int | None = None
    total_duration_ns: int | None = None
    load_duration_ns: int | None = None
    options: dict[str, Any] | None = None

    @property
    def tokens_per_sec(self) -> float | None:
        if self.eval_count and self.eval_duration_ns and self.eval_duration_ns > 0:
            return round(self.eval_count / (self.eval_duration_ns / 1_000_000_000), 2)
        return None

    def telemetry(self) -> dict[str, Any]:
        return {
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
            "prompt_eval_duration_ns": self.prompt_eval_duration_ns,
            "eval_duration_ns": self.eval_duration_ns,
            "total_duration_ns": self.total_duration_ns,
            "load_duration_ns": self.load_duration_ns,
            "tokens_per_sec": self.tokens_per_sec,
        }


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> Any:
        return None


def endpoint() -> str:
    # A different local port supports a second local server or an isolated test.
    # The host and scheme deliberately cannot be set by environment variables.
    try:
        port = int(os.environ.get("ENGINEER_OLLAMA_PORT", "11434"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise ValueError("ENGINEER_OLLAMA_PORT must be an integer from 1 to 65535") from None
    return f"http://127.0.0.1:{port}"


def call(path: str, data: Mapping[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
    origin = endpoint()
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    req = request.Request(
        origin + path,
        None if data is None else json.dumps(data).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    try:
        with client.open(req, timeout=timeout) as response:
            raw = response.read(3_000_001)
    except (error.URLError, TimeoutError) as exc:
        raise ValueError(
            f"Local Ollama request failed at {origin}: {exc}. "
            "Confirm the local Ollama server is running."
        ) from exc
    if len(raw) > 3_000_000:
        raise ValueError("Local Ollama response exceeded the limit")
    try:
        parsed = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Local Ollama returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Local Ollama returned an unexpected response")
    return parsed


def server_version() -> str | None:
    try:
        raw = call("/api/version", timeout=3.0).get("version")
        return raw if isinstance(raw, str) and raw else None
    except ValueError:
        return None


def model_info(name: str) -> dict[str, Any]:
    try:
        payload = call("/api/show", {"name": name}, timeout=5.0)
    except ValueError:
        return {}
    details = payload.get("details")
    info: dict[str, Any] = {}
    if isinstance(details, dict):
        for key in ("family", "parameter_size", "quantization_level", "format"):
            if isinstance(details.get(key), str):
                info[key] = details[key]
    return info


def installed() -> dict[str, dict[str, Any]]:
    rows = call("/api/tags").get("models")
    if not isinstance(rows, list):
        raise ValueError("Local Ollama did not return a model list")
    return {
        row["name"]: row
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("name"), str)
        and row["name"]
        and type(row.get("size")) is int
        and row["size"] > 0
        and not row.get("remote_host")
        and "cloud" not in row["name"].lower()
    }


def select(rows: Mapping[str, Mapping[str, Any]], requested: str | None = None) -> str:
    if requested:
        choices = (requested, requested + ":latest")
        for name in choices:
            if name in rows:
                return name
        raise ValueError(f"Local model is unavailable: {requested}")
    for name in PREFERRED:
        if name in rows:
            return name
    raise ValueError("Install a supported local Ollama model, or select an installed model with --model.")


def extract_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating thinking tags and markdown fences."""
    cleaned = _THINK_RE.sub("", content).strip()
    candidates = [cleaned]
    for match in _FENCE_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    # Final fallback: scan for the first balanced JSON object.
    decoder = json.JSONDecoder()
    for index, ch in enumerate(cleaned):
        if ch == "{":
            try:
                parsed, _ = decoder.raw_decode(cleaned[index:])
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
    raise ValueError("Local model returned invalid JSON")


def _int_or_none(value: Any) -> int | None:
    return value if type(value) is int else None


def generate_with_meta(
    model: str,
    system: str,
    payload: Mapping[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
    *,
    context: int = DEFAULT_NUM_CTX,
    keep_alive: str | int = "1m",
    output_format: str | Mapping[str, Any] = "json",
    think: str | bool | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = DEFAULT_SEED,
    num_predict: int = DEFAULT_NUM_PREDICT,
) -> GenerationResult:
    options: dict[str, Any] = {
        "num_ctx": context,
        "num_predict": num_predict,
        "temperature": temperature,
    }
    if seed is not None:
        options["seed"] = seed
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, sort_keys=True)},
        ],
        "format": output_format,
        "stream": False,
        "keep_alive": keep_alive,
        "options": options,
    }
    if think is not None:
        body["think"] = think
    answer = call("/api/chat", body, timeout=timeout)
    if not answer.get("done") or answer.get("done_reason") == "length":
        raise ValueError("Local model returned an incomplete response")
    message = answer.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Local model returned no visible answer")
    result = extract_json_object(content)
    return GenerationResult(
        data=result,
        model=model,
        prompt_eval_count=_int_or_none(answer.get("prompt_eval_count")),
        eval_count=_int_or_none(answer.get("eval_count")),
        prompt_eval_duration_ns=_int_or_none(answer.get("prompt_eval_duration")),
        eval_duration_ns=_int_or_none(answer.get("eval_duration")),
        total_duration_ns=_int_or_none(answer.get("total_duration")),
        load_duration_ns=_int_or_none(answer.get("load_duration")),
        options=options,
    )


def generate(
    model: str,
    system: str,
    payload: Mapping[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
    *,
    context: int = DEFAULT_NUM_CTX,
    keep_alive: str | int = "1m",
    output_format: str | Mapping[str, Any] = "json",
    think: str | bool | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int | None = DEFAULT_SEED,
    num_predict: int = DEFAULT_NUM_PREDICT,
) -> dict[str, Any]:
    return generate_with_meta(
        model,
        system,
        payload,
        timeout=timeout,
        context=context,
        keep_alive=keep_alive,
        output_format=output_format,
        think=think,
        temperature=temperature,
        seed=seed,
        num_predict=num_predict,
    ).data


def smoke(requested: Sequence[str]) -> list[dict[str, Any]]:
    rows = installed()
    results: list[dict[str, Any]] = []
    for tag in requested:
        started = time.monotonic()
        try:
            name = select(rows, tag)
            gen = generate_with_meta(
                name,
                'Return a JSON object containing only the integer field "total".',
                {"objective": "Compute 21 + 46."},
                context=4096,
                keep_alive=0,
            )
            if gen.data != {"total": 67}:
                raise ValueError("Model returned an unexpected result for the JSON fixture")
            result: dict[str, Any] = {
                "model": name,
                "status": "passed",
                "digest": rows[name].get("digest"),
                "tokens_per_sec": gen.tokens_per_sec,
            }
        except (ValueError, KeyError, TimeoutError, OSError) as exc:
            result = {"model": tag, "status": "failed", "error": str(exc)}
        results.append({**result, "seconds": round(time.monotonic() - started, 2)})
    return results


def embed(inputs: Sequence[str]) -> list[list[float]]:
    response = call(
        "/api/embed",
        {"model": EMBEDDING_MODEL, "input": list(inputs), "keep_alive": "0s", "truncate": True},
        timeout=60.0,
    )
    rows = response.get("embeddings")
    if not isinstance(rows, list) or len(rows) != len(inputs):
        raise ValueError("Ollama returned the wrong number of embeddings")
    dimension = len(rows[0]) if rows and isinstance(rows[0], list) else 0
    if not dimension or any(not isinstance(row, list) or len(row) != dimension for row in rows):
        raise ValueError("Ollama returned inconsistent embedding dimensions")
    normalized: list[list[float]] = []
    for row in rows:
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in row):
            raise ValueError("Ollama returned an invalid embedding")
        magnitude = math.hypot(*row)
        if magnitude == 0:
            raise ValueError("Ollama returned an empty embedding")
        normalized.append([float(value) / magnitude for value in row])
    return normalized


def rank(objective: str, snippets: Mapping[str, str]) -> list[str]:
    query, *rows = embed(
        [
            "Instruct: Retrieve repository source relevant to this engineering task.\nQuery: " + objective,
            *[name + "\n" + source for name, source in snippets.items()],
        ]
    )
    scores = [sum(a * b for a, b in zip(query, row, strict=True)) for row in rows]
    return [name for _, name in sorted(zip(scores, snippets, strict=True), key=lambda item: -item[0])]
