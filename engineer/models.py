import json
import math
import os
import time
from urllib import request, error

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
PREFERRED = ("qwen3.5:9b", "mimo-v2.6:9b", "mimo-v2.6:latest",
             "qwen3.5:4b", "qwen2.5-coder:7b", "qwen3.5:2b", "qwen2.5-coder:1.5b")


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def endpoint():
    # A different local port supports a second local server or an isolated test.
    # The host and scheme deliberately cannot be set by environment variables.
    try:
        port = int(os.environ.get("ENGINEER_OLLAMA_PORT", "11434"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise ValueError("ENGINEER_OLLAMA_PORT must be an integer from 1 to 65535") from None
    return f"http://127.0.0.1:{port}"


def call(path, data=None, timeout=5):
    origin = endpoint()
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    req = request.Request(origin + path,
                          None if data is None else json.dumps(data).encode(),
                          {"Content-Type": "application/json"})
    try:
        with client.open(req, timeout=timeout) as response:
            raw = response.read(3_000_001)
    except (error.URLError, TimeoutError) as exc:
        raise ValueError(f"Local Ollama request failed at {origin}: {exc}. "
                         "Confirm the local Ollama server is running.") from exc
    if len(raw) > 3_000_000:
        raise ValueError("Local Ollama response exceeded the limit")
    try:
        parsed = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Local Ollama returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Local Ollama returned an unexpected response")
    return parsed


def installed():
    rows = call("/api/tags").get("models")
    if not isinstance(rows, list):
        raise ValueError("Local Ollama did not return a model list")
    return {
        row["name"]: row for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("name"), str) and row["name"]
        and type(row.get("size")) is int and row["size"] > 0
        and not row.get("remote_host") and "cloud" not in row["name"].lower()
    }


def select(rows, requested=None):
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


def generate(model, system, payload, timeout=180, *, context=8192, keep_alive="1m", output_format="json", think=None):
    body = {
        "model": model, "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": json.dumps(payload)}],
        "format": output_format, "stream": False, "keep_alive": keep_alive,
        "options": {"num_ctx": context, "num_predict": 3072, "temperature": 0.1},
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
    try:
        result = json.loads(content)
    except ValueError as exc:
        raise ValueError("Local model returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("Local model did not return a JSON object")
    return result


def smoke(requested):
    rows = installed()
    results = []
    for tag in requested:
        started = time.monotonic()
        try:
            name = select(rows, tag)
            response = generate(
                name, 'Return a JSON object containing only the integer field "total".',
                {"objective": "Compute 21 + 46."}, context=4096, keep_alive=0,
            )
            if response != {"total": 67}:
                raise ValueError("Model returned an unexpected result for the JSON fixture")
            result = {"model": name, "status": "passed", "digest": rows[name].get("digest")}
        except (ValueError, KeyError, TimeoutError, OSError) as exc:
            result = {"model": tag, "status": "failed", "error": str(exc)}
        results.append({**result, "seconds": round(time.monotonic() - started, 2)})
    return results


def embed(inputs):
    response = call("/api/embed", {"model": EMBEDDING_MODEL, "input": inputs,
                                   "keep_alive": "0s", "truncate": True}, timeout=60)
    rows = response.get("embeddings")
    if not isinstance(rows, list) or len(rows) != len(inputs):
        raise ValueError("Ollama returned the wrong number of embeddings")
    dimension = len(rows[0]) if rows and isinstance(rows[0], list) else 0
    if not dimension or any(not isinstance(row, list) or len(row) != dimension for row in rows):
        raise ValueError("Ollama returned inconsistent embedding dimensions")
    normalized = []
    for row in rows:
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in row):
            raise ValueError("Ollama returned an invalid embedding")
        magnitude = math.hypot(*row)
        if magnitude == 0:
            raise ValueError("Ollama returned an empty embedding")
        normalized.append([value / magnitude for value in row])
    return normalized


def rank(objective, snippets):
    query, *rows = embed([
        "Instruct: Retrieve repository source relevant to this engineering task.\nQuery: " + objective,
        *[name + "\n" + source for name, source in snippets.items()],
    ])
    scores = [sum(a * b for a, b in zip(query, row)) for row in rows]
    return [name for _, name in sorted(zip(scores, snippets), key=lambda item: -item[0])]
