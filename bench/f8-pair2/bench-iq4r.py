#!/usr/bin/env python3
import argparse, http.client, json, time, re, statistics, os

HOST = "127.0.0.1"
PORT = 8000
MODEL = "qwen4-35b-a3b-iq4r-v4-df2"
API_KEY = os.environ.get("RADIANCE_API_KEY", "")


def auth_headers(extra=None):
    h = dict(extra or {})
    if API_KEY:
        h["Authorization"] = "Bearer " + API_KEY
    return h

CODE_CONTEXT = '''import asyncio
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, Optional, Tuple, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class TTLCache(Generic[K, V]):
    """A simple non-thread-safe LRU cache with per-entry expiry."""

    def __init__(self, maxsize: int = 128, ttl: float = 60.0) -> None:
        self._maxsize = maxsize
        self._ttl = ttl
        self._data: "OrderedDict[K, Tuple[V, float]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: K) -> Optional[V]:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            value, expires_at = item
            if expires_at < time.monotonic():
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: K, value: V, ttl: Optional[float] = None) -> None:
        with self._lock:
            expires_at = time.monotonic() + (self._ttl if ttl is None else ttl)
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (value, expires_at)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def delete(self, key: K) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def purge_expired(self) -> int:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (_, e) in self._data.items() if e < now]
            for k in expired:
                del self._data[k]
            return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class AsyncLRUCache(Generic[K, V]):
    """Async wrapper that serialises access to a TTLCache."""

    def __init__(self, maxsize: int = 128, ttl: float = 60.0) -> None:
        self._cache = TTLCache(maxsize=maxsize, ttl=ttl)

    async def get(self, key: K) -> Optional[V]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._cache.get, key)

    async def set(self, key: K, value: V, ttl: Optional[float] = None) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._cache.set, key, value, ttl)

    async def delete(self, key: K) -> bool:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._cache.delete, key)


@dataclass
class RequestRecord:
    request_id: str
    created_at: float = field(default_factory=time.time)
    status: str = "pending"
    attempts: int = 0
    payload: Dict[str, Any] = field(default_factory=dict)


class RequestQueue:
    """Bounded queue with retry accounting, used by the worker pool below."""

    def __init__(self, capacity: int = 256) -> None:
        self._capacity = capacity
        self._items = deque()
        self._inflight = 0
        self._condition = threading.Condition()

    def put(self, record: RequestRecord) -> None:
        with self._condition:
            while len(self._items) >= self._capacity:
                self._condition.wait()
            self._items.append(record)
            self._condition.notify()

    def get(self) -> Optional[RequestRecord]:
        with self._condition:
            while not self._items:
                self._condition.wait(timeout=1.0)
            return self._items.popleft()

    def mark_done(self, record: RequestRecord, ok: bool) -> None:
        with self._condition:
            self._inflight = max(0, self._inflight - 1)
            record.status = "done" if ok else "failed"
            self._condition.notify_all()

    def stats(self) -> Dict[str, int]:
        with self._condition:
            return {"queued": len(self._items), "inflight": self._inflight}


async def retry(fn: Callable[[], Any], attempts: int = 3, delay: float = 0.25) -> Any:
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            await asyncio.sleep(delay * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def chunked(items, size: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
'''

PREFILL_PROMPT = (
    "Here is a Python module implementing a TTL LRU cache, async wrapper, request queue, "
    "retry helper and batching utility. Refactor it carefully to fix the undefined names "
    "(deque import), improve thread safety and cancellation handling, and explain the key "
    "changes in 5 concise bullet points.\n\n```python\n"
    + CODE_CONTEXT
    + "\n```\n\nProvide a concise refactoring review."
)

PROMPTS = {
    "chat": (
        "Explain in concise technical terms the key architectural differences between "
        "AMD RDNA2 and RDNA3 GPUs, focusing on compute units, matrix cores, "
        "and ray tracing."
    ),
    "code": (
        "Implement a thread-safe LRU cache with TTL in Python, including unit tests. "
        "Return only complete Python code."
    ),
    "prefill": PREFILL_PROMPT,
}


def req_json(method: str, path: str, body=None, timeout=30):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    headers = auth_headers({"Content-Type": "application/json"} if body is not None else None)
    data = json.dumps(body) if body is not None else None
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", "replace")
    conn.close()
    try:
        return resp.status, json.loads(raw)
    except Exception:
        return resp.status, raw


def reset_prefix_cache():
    try:
        req_json("POST", "/reset_prefix_cache", {})
    except Exception as e:
        print("reset_prefix_cache failed:", e)


def get_metrics():
    conn = http.client.HTTPConnection(HOST, PORT, timeout=10)
    conn.request("GET", "/metrics", headers=auth_headers())
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", "replace")
    conn.close()
    out = {}
    for line in raw.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r'^([^\s{]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)', line)
        if not m:
            continue
        name, val = m.group(1), m.group(2)
        if name in (
            "radiance:draft_tokens_total",
            "radiance:draft_accepted_total",
            "radiance:draft_acceptance_ratio",
            "radiance:engine_steps_total",
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "radiance:decode_rows_unspeculated_total",
            "radiance:decode_rows_total",
            "radiance:prefill_steps_total",
            "radiance:decode_steps_total",
        ):
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out


def stream_chat(prompt: str, max_tokens: int):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection(HOST, PORT, timeout=900)
    raw_body = json.dumps(body).encode()
    t0 = time.perf_counter()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=raw_body,
        headers=auth_headers({"Content-Type": "application/json"}),
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    t_headers = time.perf_counter()
    first_tok_t = None
    last_tok_t = None
    token_chunks = 0
    pieces = []
    timings = None
    usage = None
    buf = b""
    while True:
        line = resp.readline()
        if not line:
            break
        t_chunk = time.perf_counter()
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if "timings" in obj:
            timings = obj["timings"]
        if "usage" in obj and obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []) or []:
            delta = ch.get("delta") or {}
            text = delta.get("content") or delta.get("reasoning_content") or ""
            if text:
                if first_tok_t is None:
                    first_tok_t = t_chunk
                last_tok_t = t_chunk
                token_chunks += 1
                pieces.append(text)
    t_end = time.perf_counter()
    conn.close()
    content = "".join(pieces)
    prompt_tokens = usage.get("prompt_tokens") if usage else None
    completion_tokens = usage.get("completion_tokens") if usage else None
    ttft_client_ms = (first_tok_t - t0) * 1000 if first_tok_t else None
    decode_window = (last_tok_t - first_tok_t) if (first_tok_t and last_tok_t) else None
    decode_tok_s_client = None
    if decode_window and decode_window > 0 and completion_tokens and completion_tokens > 1:
        decode_tok_s_client = (completion_tokens - 1) / decode_window
    res = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "token_chunks": token_chunks,
        "client_ttft_ms": ttft_client_ms,
        "client_decode_tok_s": decode_tok_s_client,
        "client_total_ms": (t_end - t0) * 1000,
        "server_timings": timings,
        "usage": usage,
        "content": content,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup-max-tokens", type=int, default=32)
    args = ap.parse_args()

    results = {"label": args.label, "model": MODEL, "tests": [], "warmup": None}

    # Warmup
    reset_prefix_cache()
    m0 = get_metrics()
    w = stream_chat("Say hello in one sentence.", args.warmup_max_tokens)
    m1 = get_metrics()
    results["warmup"] = {
        "prompt_tokens": w["prompt_tokens"],
        "completion_tokens": w["completion_tokens"],
        "server_timings": w["server_timings"],
        "metrics_delta": {k: m1.get(k, 0) - m0.get(k, 0) for k in set(m0) | set(m1)},
    }
    print(f"[warmup] prompt={w['prompt_tokens']} gen={w['completion_tokens']} "
          f"ttft={w['client_ttft_ms']:.1f}ms")

    plan = [
        ("chat", 2, 256),
        ("code", 2, 512),
        ("prefill", 1, 256),
    ]
    for name, reps, max_tokens in plan:
        for rep in range(reps):
            reset_prefix_cache()
            before = get_metrics()
            r = stream_chat(PROMPTS[name], max_tokens)
            after = get_metrics()
            delta = {k: after.get(k, 0) - before.get(k, 0) for k in set(before) | set(after)}
            rec = {
                "name": name,
                "rep": rep + 1,
                "max_tokens": max_tokens,
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "token_chunks": r["token_chunks"],
                "client_ttft_ms": r["client_ttft_ms"],
                "client_decode_tok_s": r["client_decode_tok_s"],
                "client_total_ms": r["client_total_ms"],
                "server_timings": r["server_timings"],
                "usage": r["usage"],
                "metrics_delta": delta,
                "content": r["content"],
            }
            results["tests"].append(rec)
            t = r["server_timings"] or {}
            print(
                f"[{name} #{rep+1}] prompt={r['prompt_tokens']} gen={r['completion_tokens']} "
                f"client_ttft={r['client_ttft_ms']:.1f}ms srv_ttft={t.get('ttft_ms', 0):.1f}ms "
                f"prefill={t.get('prompt_per_second', 0):.2f} tok/s "
                f"decode_srv={t.get('predicted_per_second', 0):.2f} tok/s "
                f"decode_cli={r['client_decode_tok_s'] or 0:.2f} tok/s "
                f"draft_toks={delta.get('radiance:draft_tokens_total',0):.0f} "
                f"draft_acc={delta.get('radiance:draft_accepted_total',0):.0f} "
                f"steps={delta.get('radiance:engine_steps_total',0):.0f}"
            )
            if name == "code" and rep == 0:
                lines = [ln for ln in r["content"].splitlines() if ln.strip()]
                print("  --- code snippet (first 5 non-empty lines) ---")
                for ln in lines[:5]:
                    print("  " + ln[:140])
                print("  --- end snippet ---")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
