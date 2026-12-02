import json
import math
import time
from urllib import request, error

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
PREFERRED = ("qwen3.5:9b", "mimo-v2.6:9b", "mimo-v2.6:latest",
             "qwen3.5:4b", "qwen2.5-coder:7b", "qwen3.5:2b", "qwen2.5-coder:1.5b")


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def call(path, data=None, timeout=5):
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    req = request.Request("http://127.0.0.1:11434" + path,
                          None if data is None else json.dumps(data).encode(),
                          {"Content-Type": "application/json"})
    try:
        with client.open(req, timeout=timeout) as response:
            return json.loads(response.read(3_000_000))
    except error.URLError as exc:
        raise ValueError(f"Local Ollama request failed: {exc}") from exc


def installed():
    rows = call("/api/tags").get("models", [])
    return {row["name"]: row for row in rows if row.get("name") and row.get("size", 0) > 0
            and not row.get("remote_host") and "cloud" not in row["name"].lower()}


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
    content = answer["message"]["content"]
    if not content.strip():
        raise ValueError("Local model returned no visible answer")
    result = json.loads(content)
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
