#!/usr/bin/env python3
"""F15 boot-fill benchmark: the idle fill in the window before the first step.

One boot is one arm (the boot fill happens once per process, so it cannot be repeated inside a
boot). Measured per boot, with per-request and per-idle /stats deltas:
  - boot.idle:  3 s of idle right after the server is ready and before any request: the
                window arena_tick refused to fill with an unranked (cold) heat ranking
  - boot.B:     the FIRST request of the process, a short prompt: its H2D, streamed MiB,
                starved_slab and TTFT are what the boot fill is supposed to have paid
  - one1.A:     a 1298-token prefill with max_tokens=1 (steps large, then no step to lower
                the floor)
  - one1.idle:  3 s of idle, the mid-run fill F11 measured (unchanged by this phase)
  - one1.B:     the short request that follows it
  - one1#2:     the same cell once more, so a boot yields two mid-run cells

The metrics are counters, not timings (docs/ABBA.md §1): H2D MiB, streamed MiB, starved_slab,
promotions, dispatches, and TTFT as the cost they are paid in.
"""
import argparse
import http.client
import json
import os
import statistics
import threading
import time

HOST = "127.0.0.1"
PORT = 8000
MODEL = "qwen4-35b-a3b-iq4r-v4-df2"
API_KEY = os.environ.get("RADIANCE_API_KEY", "")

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
    + "\n```\n\nProvide a concise refactoring review, then write the full refactored module "
    "with comprehensive docstrings and unit tests for every class and edge case."
)

SHORT_PROMPT = (
    "Explain in concise technical terms the key architectural differences between "
    "AMD RDNA2 and RDNA3 GPUs, focusing on compute units, matrix cores, "
    "and ray tracing."
)


def auth_headers(extra=None):
    h = dict(extra or {})
    if API_KEY:
        h["Authorization"] = "Bearer " + API_KEY
    return h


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
    st, _ = req_json("POST", "/reset_prefix_cache", {})
    if st != 200:
        raise RuntimeError(f"reset_prefix_cache HTTP {st}")


def get_stats_snapshot(t_ref: float = 0.0):
    st, data = req_json("GET", "/stats", timeout=10)
    t_now = time.perf_counter()
    if st != 200 or not isinstance(data, dict):
        return {"t_ms": round((t_now - t_ref) * 1000.0, 2), "err": st}
    ex = data.get("experts") or {}
    lk = data.get("link") or {}
    return {
        "t_ms": round((t_now - t_ref) * 1000.0, 2),
        "flex_mib": round(float(ex.get("flex_bytes", 0)) / (1024 * 1024), 2),
        "flex_cap_mib": round(float(ex.get("flex_capacity", 0)) / (1024 * 1024), 2),
        "promotions": int(ex.get("promotions", 0)),
        "demotions": int(ex.get("demotions", 0)),
        "dispatches": int(ex.get("dispatches", 0)),
        "starved_slab": int(ex.get("starved_slab", 0)),
        "h2d_mib": round(float(lk.get("h2d_bytes", 0)) / (1024 * 1024), 2),
        "d2h_mib": round(float(lk.get("d2h_bytes", 0)) / (1024 * 1024), 2),
        "staged_mib": round(float(lk.get("staged_bytes", 0)) / (1024 * 1024), 2),
        "prefetch_mib": round(float(lk.get("prefetch_bytes", 0)) / (1024 * 1024), 2),
        "stream_mib": round(float(lk.get("stream_bytes", 0)) / (1024 * 1024), 2),
        "routed": int(ex.get("routed", 0)),
        "routed_res": int(ex.get("routed_res", 0)),
    }


class StatsPoller:
    def __init__(self, t_ref: float, interval_s: float = 0.05):
        self.t_ref = t_ref
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._th.start()

    def stop(self):
        self._stop.set()
        self._th.join(timeout=5)
        return self.samples

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(get_stats_snapshot(self.t_ref))
            except Exception as exc:
                self.samples.append({"t_ms": round((time.perf_counter() - self.t_ref) * 1000.0, 2), "err": str(exc)})
            self._stop.wait(self.interval_s)


def stream_chat_traced(prompt: str, max_tokens: int, poll_interval_s: float = 0.05):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    raw_body = json.dumps(body).encode()
    t0 = time.perf_counter()
    s_before = get_stats_snapshot(t0)
    poller = StatsPoller(t0, interval_s=poll_interval_s)
    poller.start()

    conn = http.client.HTTPConnection(HOST, PORT, timeout=900)
    t_req = time.perf_counter()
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
        poller.stop()
        raise RuntimeError(f"HTTP {resp.status}: {err}")

    chunks = []
    timings = None
    usage = None
    prev_t = None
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
                rel_ms = (t_chunk - t_req) * 1000.0
                dt_ms = (t_chunk - prev_t) * 1000.0 if prev_t is not None else rel_ms
                chunks.append({
                    "idx": len(chunks),
                    "t_ms": round(rel_ms, 2),
                    "dt_ms": round(dt_ms, 2),
                    "len": len(text),
                })
                prev_t = t_chunk

    t_end = time.perf_counter()
    conn.close()
    samples = poller.stop()
    s_after = get_stats_snapshot(t0)

    # Group speculative bursts (chunks arriving < 1.5 ms apart belong to the same engine step).
    steps = []
    for c in chunks:
        if not steps or c["dt_ms"] >= 1.5:
            steps.append({
                "step": len(steps),
                "first_chunk_idx": c["idx"],
                "t_ms": c["t_ms"],
                "gap_ms": c["dt_ms"],
                "n_chunks": 1,
            })
        else:
            steps[-1]["n_chunks"] += 1

    ttft_ms = chunks[0]["t_ms"] if chunks else None
    first_dec_step_ms = steps[1]["gap_ms"] if len(steps) >= 2 else None
    max_dec_step = max(steps[1:], key=lambda x: x["gap_ms"]) if len(steps) >= 2 else None
    med_dec_step_ms = round(statistics.median([s["gap_ms"] for s in steps[1:]]), 2) if len(steps) >= 2 else None

    return {
        "prompt_tokens": usage.get("prompt_tokens") if usage else None,
        "completion_tokens": usage.get("completion_tokens") if usage else None,
        "ttft_ms": ttft_ms,
        "first_dec_step_ms": first_dec_step_ms,
        "med_dec_step_ms": med_dec_step_ms,
        "max_dec_step": max_dec_step,
        "total_ms": round((t_end - t_req) * 1000.0, 2),
        "n_steps": len(steps),
        "steps": steps,
        "server_timings": timings,
        "stats_before": s_before,
        "stats_after": s_after,
        "stats_delta": {
            "promotions": s_after["promotions"] - s_before["promotions"],
            "demotions": s_after["demotions"] - s_before["demotions"],
            "dispatches": s_after["dispatches"] - s_before["dispatches"],
            "starved_slab": s_after["starved_slab"] - s_before["starved_slab"],
            "routed": s_after["routed"] - s_before["routed"],
            "routed_res": s_after["routed_res"] - s_before["routed_res"],
            "h2d_mib": round(s_after["h2d_mib"] - s_before["h2d_mib"], 2),
            "d2h_mib": round(s_after["d2h_mib"] - s_before["d2h_mib"], 2),
            "staged_mib": round(s_after["staged_mib"] - s_before["staged_mib"], 2),
            "prefetch_mib": round(s_after["prefetch_mib"] - s_before["prefetch_mib"], 2),
            "stream_mib": round(s_after["stream_mib"] - s_before["stream_mib"], 2),
            "flex_before_mib": s_before["flex_mib"],
            "flex_after_mib": s_after["flex_mib"],
            "flex_cap_before_mib": s_before["flex_cap_mib"],
            "flex_cap_after_mib": s_after["flex_cap_mib"],
        },
        "stats_trace": samples,
    }


def idle_traced(seconds: float, interval_s: float = 0.25):
    t0 = time.perf_counter()
    samples = []
    while True:
        samples.append(get_stats_snapshot(t0))
        rem = seconds - (time.perf_counter() - t0)
        if rem <= 0:
            break
        time.sleep(min(interval_s, rem))
    return samples


def summarize_req(tag: str, r: dict):
    d = r["stats_delta"]
    st = r["server_timings"] or {}
    p_ms = st.get("prompt_ms")
    tps = st.get("predicted_per_second")
    p_s = f"{p_ms:.1f}ms" if isinstance(p_ms, (int, float)) else "n/a"
    tps_s = f"{tps:.1f}" if isinstance(tps, (int, float)) else "n/a"
    mx = r["max_dec_step"]
    mx_s = f"step#{mx['step']}={mx['gap_ms']:.1f}ms@t={mx['t_ms']:.0f}ms" if mx else "n/a"
    srv_ttft = st.get("ttft_ms")
    srv_s = f"{srv_ttft:.1f}ms" if isinstance(srv_ttft, (int, float)) else "n/a"
    print(
        f"  [{tag:14s}] p={r['prompt_tokens']} g={r['completion_tokens']} "
        f"ttft={r['ttft_ms']}ms(srv={srv_s},srv_p={p_s}) "
        f"dec1={r['first_dec_step_ms']}ms med_step={r['med_dec_step_ms']}ms max={mx_s} "
        f"tps={tps_s} total={r['total_ms']:.0f}ms | "
        f"flex={d['flex_before_mib']:.0f}/{d['flex_cap_before_mib']:.0f}->"
        f"{d['flex_after_mib']:.0f}/{d['flex_cap_after_mib']:.0f}MiB "
        f"promo=+{d['promotions']} disp=+{d['dispatches']} starved=+{d['starved_slab']} "
        f"h2d=+{d['h2d_mib']:.0f}MiB stream=+{d['stream_mib']:.0f}MiB "
        f"stg={d['staged_mib']:.0f}MiB",
        flush=True,
    )


def summarize_idle(tag: str, samples: list):
    a, b = samples[0], samples[-1]
    print(
        f"  [{tag:14s}] {b['t_ms']:.0f}ms | "
        f"flex={a['flex_mib']:.0f}/{a['flex_cap_mib']:.0f}->"
        f"{b['flex_mib']:.0f}/{b['flex_cap_mib']:.0f}MiB "
        f"promo=+{b['promotions']-a['promotions']} "
        f"starved=+{b['starved_slab']-a['starved_slab']} "
        f"h2d=+{b['h2d_mib']-a['h2d_mib']:.0f}MiB",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--idle-s", type=float, default=3.0)
    ap.add_argument("--b-max-tokens", type=int, default=64)
    args = ap.parse_args()

    out = {"label": args.label, "model": MODEL, "idle_s": args.idle_s, "reps": args.reps,
           "runs": []}

    # The counters the whole boot started from, before anything ran, so the boot fill's own bytes
    # are a difference of two readings of /stats and not a sum of per-request deltas.
    s0 = get_stats_snapshot(0.0)
    out["stats_at_ready"] = s0
    print(f"=== F15 bench ({args.label}) ===", flush=True)
    print(f"  [ready           ] h2d={s0['h2d_mib']:.0f}MiB stream={s0['stream_mib']:.0f}MiB "
          f"promo={s0['promotions']} disp={s0['dispatches']} starved={s0['starved_slab']} "
          f"flex={s0['flex_mib']:.0f}/{s0['flex_cap_mib']:.0f}MiB", flush=True)

    for rep in range(args.reps):
        print(f"\n--- Boot {rep + 1}/{args.reps} ---", flush=True)

        # boot: no request has run yet. This idle window is the one arena_tick refused to fill
        # while the heat ranking was cold.
        reset_prefix_cache()
        idl = idle_traced(args.idle_s, 0.25)
        summarize_idle("boot.idle", idl)
        entry = {"rep": rep, "scenario": "boot", "idle": idl}
        rb = stream_chat_traced(SHORT_PROMPT, args.b_max_tokens, poll_interval_s=0.025)
        summarize_req("boot.B", rb)
        entry["B"] = rb
        out["runs"].append(entry)

        idle_traced(1.0, 0.25)

        # one1: a prefill with one token leaves the floor high and the arena unlent, then the
        # 3 s idle lowers it and fills -- F11's cell, unchanged by this phase.
        for k in range(2):
            name = "one1" if k == 0 else "one1#2"
            reset_prefix_cache()
            ra = stream_chat_traced(PREFILL_PROMPT, 1, poll_interval_s=0.1)
            summarize_req(f"{name}.A", ra)
            entry = {"rep": rep, "scenario": name, "A": ra}
            reset_prefix_cache()
            idl = idle_traced(args.idle_s, 0.25)
            summarize_idle(f"{name}.idle", idl)
            entry["idle"] = idl
            rb = stream_chat_traced(SHORT_PROMPT, args.b_max_tokens, poll_interval_s=0.025)
            summarize_req(f"{name}.B", rb)
            entry["B"] = rb
            out["runs"].append(entry)
            idle_traced(0.5, 0.25)

    s1 = get_stats_snapshot(0.0)
    out["stats_at_end"] = s1
    out["boot_fill"] = {
        "h2d_mib": round(out["runs"][0]["idle"][-1]["h2d_mib"] - s0["h2d_mib"], 2),
        "promotions": out["runs"][0]["idle"][-1]["promotions"] - s0["promotions"],
        "starved_slab": out["runs"][0]["idle"][-1]["starved_slab"] - s0["starved_slab"],
    }
    out["run_total"] = {
        "h2d_mib": round(s1["h2d_mib"] - s0["h2d_mib"], 2),
        "d2h_mib": round(s1["d2h_mib"] - s0["d2h_mib"], 2),
        "staged_mib": round(s1["staged_mib"] - s0["staged_mib"], 2),
        "stream_mib": round(s1["stream_mib"] - s0["stream_mib"], 2),
        "promotions": s1["promotions"] - s0["promotions"],
        "demotions": s1["demotions"] - s0["demotions"],
        "dispatches": s1["dispatches"] - s0["dispatches"],
        "starved_slab": s1["starved_slab"] - s0["starved_slab"],
        "routed": s1["routed"] - s0["routed"],
        "routed_res": s1["routed_res"] - s0["routed_res"],
    }
    print(f"\n  [run total       ] h2d=+{out['run_total']['h2d_mib']:.0f}MiB "
          f"stream=+{out['run_total']['stream_mib']:.0f}MiB "
          f"stg=+{out['run_total']['staged_mib']:.0f}MiB "
          f"promo=+{out['run_total']['promotions']} "
          f"starved=+{out['run_total']['starved_slab']} "
          f"disp=+{out['run_total']['dispatches']}", flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
