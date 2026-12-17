"""Text-only OpenAI-compatible requests and a local content-addressed cache."""

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import numpy as np


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}")
    try:
        temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
                        + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def endpoint(prefix="OPENAI"):
    base = os.getenv(prefix + "_BASE_URL", "").strip().rstrip("/")
    key = os.getenv(prefix + "_API_KEY", "").strip()
    if not base or not key or "your-provider.example" in base:
        raise ValueError(f"Set {prefix}_BASE_URL and {prefix}_API_KEY in .env or the shell.")
    parsed = urlsplit(base)
    local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    if (not parsed.hostname or parsed.query or parsed.fragment or parsed.username
            or not (parsed.scheme == "https" or (local and parsed.scheme == "http"))):
        raise ValueError(f"Invalid {prefix}_BASE_URL. Use HTTPS or a loopback HTTP address.")
    return base, key


class API:
    """Cache only successful calls. Distinct sampling slots never share a chat draw."""

    def __init__(self, root, namespace, benchmark=False):
        self.service = endpoint()
        self.solver = self.service
        if benchmark and (os.getenv("SOLVER_BASE_URL") or os.getenv("SOLVER_API_KEY")):
            self.solver = endpoint("SOLVER")
        self.scope = digest([namespace, self.service[0]])
        self.solver_scope = digest(self.solver[0])
        self.directory = root / "cache" / self.scope[:24]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "requests.sqlite3", timeout=60,
                                  check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (id TEXT PRIMARY KEY, val BLOB)")
        self.lock = threading.Lock()
        local_only = all(urlsplit(base).hostname in {"127.0.0.1", "localhost", "::1"}
                         for base, _ in (self.service, self.solver))
        self.client = httpx.Client(timeout=httpx.Timeout(180, connect=20),
                                   follow_redirects=False, trust_env=not local_only)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.client.close()
        self.db.close()

    def _get(self, key):
        with self.lock:
            row = self.db.execute("SELECT val FROM cache WHERE id=?", (key,)).fetchone()
        return row[0] if row else None

    def _put(self, items):
        with self.lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?)", items)

    def _post(self, endpoint_config, route, payload):
        base, key = endpoint_config
        for attempt in range(4):
            try:
                response = self.client.post(base + route, json=payload,
                                            headers={"Authorization": "Bearer " + key})
            except httpx.TransportError as exc:
                error = type(exc).__name__
            else:
                if response.is_success:
                    return response.json()
                error = f"HTTP {response.status_code}"
                if response.status_code not in (408, 409, 429) and response.status_code < 500:
                    break
            if attempt < 3:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{route} failed for {payload['model']} ({error}). "
                           "Check endpoint, permissions, model ID and request options.")

    def chat(self, model, prompt, slot, *, system=None, temperature=0.0,
             solver=False, parse=None, **options):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        if not all(isinstance(m["content"], str) for m in messages):
            raise TypeError("Chat messages must be text.")
        payload = dict(model=model, messages=messages, temperature=temperature, **options)
        provider = self.solver if solver else self.service
        key = digest(["chat", provider[0], slot, payload])
        saved = self._get(key)
        if saved is not None:
            return json.loads(saved)
        for _ in range(3):
            result = self._post(provider, "/chat/completions", payload)
            try:
                text = result["choices"][0]["message"]["content"]
                if not isinstance(text, str) or not text.strip():
                    continue
                value = parse(text.strip()) if parse else text.strip()
            except (KeyError, IndexError, ValueError, TypeError):
                continue
            self._put([(key, json.dumps(value, ensure_ascii=False, allow_nan=False))])
            return value
        raise ValueError(f"Three invalid chat responses for {model}, slot {slot}.")

    def embed(self, model, texts):
        """Return a matrix of L2-normalized vectors in input order."""
        texts = [" ".join(t.split()) for t in texts]
        if not texts or not all(texts):
            raise ValueError("Embedding inputs must be nonempty text.")
        keys = [digest(["embedding", model, t]) for t in texts]
        vectors, pending = {}, {}
        for key, text in zip(keys, texts):
            saved = self._get(key)
            if saved is None:
                pending[key] = text
            else:
                vectors[key] = np.frombuffer(saved, dtype="<f4")
        missing = list(pending)
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            payload = {"model": model, "input": [pending[k] for k in batch],
                       "encoding_format": "float"}
            response = self._post(self.service, "/embeddings", payload)
            rows = sorted(response["data"], key=lambda x: x["index"])
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise ValueError("Incomplete or duplicate embedding indices.")
            matrix = np.asarray([r["embedding"] for r in rows], dtype="<f4")
            if matrix.ndim != 2 or not np.isfinite(matrix).all():
                raise ValueError("Invalid embedding matrix.")
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if np.any(norms == 0) or not np.isfinite(norms).all():
                raise ValueError("Invalid embedding norm.")
            normalized = (matrix / norms).astype("<f4")
            self._put([(k, v.tobytes()) for k, v in zip(batch, normalized)])
            vectors.update(zip(batch, normalized))
        return np.stack([vectors[k] for k in keys])
