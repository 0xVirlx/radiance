#!/usr/bin/env python3
"""Watch the engine's pinned host range for swap, without root and without a card.

F14 asks one question: during the 3 s idle of F11's `short_a.B` cell, does the
21.78 GiB range the engine failed to `mlock2` move to swap?  `Swap:` on that
range in `/proc/<pid>/smaps` is the witness; `/proc/vmstat` `pswpin`/`pswpout`
say that swap moved *somewhere* and cannot say where, so they are recorded
beside it and never instead of it.

The range is named by the engine itself: `core/device/aql.cpp` logs
`the pinned range 0x... (21.78 GiB) could not be locked against swap
(mlock2: Cannot allocate memory), RLIMIT_MEMLOCK is 8.00 MiB`.  That address
is the base of the mapping `pin_pieces` made, so `PodPool` parses it from the
container log and then finds the VMA whose start is that address.  If the log
line is missing the largest anonymous private mapping is used and flagged
`source: "largest-anon"`, so a result never silently describes a different
range than the one the evidence is about.
"""
import os
import re
import subprocess
import threading
import time

_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S{4}) \S+ (\S+) (\d+)")
_RANGE_LINE = re.compile(
    r"the pinned range (0x[0-9a-f]+) \(([\d.]+) (GiB|MiB|KiB|B)\) could not be locked"
)
_UNIT_MIB = {"GiB": 1024.0, "MiB": 1.0, "KiB": 1.0 / 1024.0, "B": 1.0 / 1048576.0}

_KB = ("Size", "Rss", "Pss", "Pss_Dirty", "Private_Dirty", "Private_Clean",
       "Anonymous", "AnonHugePages", "Swap", "SwapPss", "Locked",
       "THPeligible")


def _km(v):
    return int(v.split()[0]) / 1024.0  # kB -> MiB


def _anon(m):
    """dev 00:00 and inode 0: a private anonymous mapping, as the pool is."""
    return m.group(4) == "00:00" and m.group(5) == "0"


def read_smaps_vma(pid, base):
    """Fields of the VMA containing `base`, plus contiguous anonymous successors.

    `mlock2` does not split the mapping, so normally this is one VMA.  It is
    summed rather than assumed so a range the kernel did split does not report
    a partial `Swap:`.
    """
    path = "/proc/%d/smaps" % pid
    want = set(_KB)
    out = None
    cur = None
    prev_end = None
    with open(path, "r") as f:
        for line in f:
            m = _HEADER.match(line)
            if m:
                start, end = int(m.group(1), 16), int(m.group(2), 16)
                if out is not None and cur is not None:
                    # Take contiguous anonymous successors of the pool VMA.
                    if (start == prev_end and out["n_vmas"] < 8
                            and start <= out["_end"]):
                        if m.group(3) == "rw-p" and _anon(m):
                            out["n_vmas"] += 1
                            out["_end"] = end
                            prev_end = end
                            cur = {k: 0.0 for k in want}
                            continue
                    break
                if out is None:
                    if start <= base < end:
                        out = {k: 0.0 for k in want}
                        out.update({"start": start, "end": end, "_end": end,
                                    "n_vmas": 1, "path": "anon" if _anon(m) else "file"})
                        cur = out
                        prev_end = end
                        continue
                    if start > base:
                        break
                continue
            if cur is not None:
                k, _, v = line.partition(":")
                k = k.strip()
                if k in cur:
                    cur[k] = _km(v)
    if out is not None:
        out.pop("_end", None)
    return out


def read_smaps_rollup(pid):
    """Process-wide aggregate, ±1 page count of the same range in it."""
    out = {}
    try:
        with open("/proc/%d/smaps_rollup" % pid, "r") as f:
            for line in f:
                k, _, v = line.partition(":")
                k = k.strip()
                if k in _KB:
                    out[k] = _km(v)
    except OSError as exc:
        out["err"] = str(exc)
    return out


def read_status(pid):
    out = {}
    try:
        with open("/proc/%d/status" % pid, "r") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("VmPeak", "VmSize", "VmLck", "VmPin", "VmHWM", "VmRSS"):
                    out[k] = _km(v)
    except OSError as exc:
        out["err"] = str(exc)
    return out


def read_vmstat():
    out = {}
    try:
        with open("/proc/vmstat", "r") as f:
            for line in f:
                k, _, v = line.partition(" ")
                if k in ("pswpin", "pswpout", "pgmajfault"):
                    out[k] = int(v)
    except OSError as exc:
        out["err"] = str(exc)
    return out


def read_meminfo():
    out = {}
    want = ("MemAvailable", "SwapTotal", "SwapFree", "SwapCached", "Dirty",
            "Writeback", "Unevictable")
    with open("/proc/meminfo", "r") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in want:
                out[k] = int(v.split()[0]) / 1024.0  # kB -> MiB
    return out


def read_faults(pid):
    """minflt / majflt from /proc/<pid>/stat (fields 10 and 12, 1-based)."""
    try:
        with open("/proc/%d/stat" % pid, "r") as f:
            raw = f.read()
        fields = raw[raw.rfind(")") + 2:].split()
        return {"minflt": int(fields[7]), "majflt": int(fields[9])}
    except (OSError, IndexError, ValueError) as exc:
        return {"err": str(exc)}


def find_engine_pid(container, marker):
    """The engine's host pid.

    Matched on `/proc/<pid>/exe`, not on the command line alone: `podman run`
    itself and anything else quoting the config path would otherwise match, and
    the container's own pid namespace reports the engine as pid 1, whose smaps
    is not ours to read.  `podman top` is only a fallback for a renamed binary.
    """
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == me:
            continue
        pid = int(entry)
        try:
            exe = os.readlink("/proc/%d/exe" % pid)
        except OSError:
            continue
        if "radiance" not in os.path.basename(exe):
            continue
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if marker in cmd:
            return pid
    return None


def container_warning(container):
    """The engine's own line naming the range, verbatim, and its address."""
    try:
        log = subprocess.run(["podman", "logs", container], capture_output=True,
                             text=True, timeout=60)
    except subprocess.SubprocessError as exc:
        return {"line": None, "err": str(exc)}
    text = (log.stdout or "") + (log.stderr or "")
    line = None
    for ln in text.splitlines():
        if "the pinned range" in ln:
            line = ln.strip()
            break
    out = {"line": line, "base": None, "size_mib": None}
    if line:
        m = _RANGE_LINE.search(line)
        if m:
            out["base"] = int(m.group(1), 16)
            out["size_mib"] = round(float(m.group(2)) * _UNIT_MIB[m.group(3)], 4)
    for ln in text.splitlines():
        if "system    kernel" in ln and "memlock" in ln:
            out["sysinfo_line"] = ln.strip()
            break
    return out


class Pool:
    """The range under test, resolved once, plus one verbatim log line."""

    def __init__(self, container, pid, marker="/bench/f14-memlock/config.yaml"):
        self.container = container
        self.pid = pid or find_engine_pid(container, marker)
        if self.pid is None:
            raise RuntimeError("no radiance process with %r on its command line" % marker)
        self.log = container_warning(container)
        self.base = self.log.get("base")
        self.source = "log"
        vma = read_smaps_vma(self.pid, self.base) if self.base is not None else None
        if not vma:
            self.base, vma = self._largest_anon()
            self.source = "largest-anon" if self.base is not None else "none"
        self.vma = vma or {}

    def _largest_anon(self):
        best, cur, seen = (None, None), None, None
        with open("/proc/%d/smaps" % self.pid, "r") as f:
            for line in f:
                m = _HEADER.match(line)
                if m:
                    if cur is not None and cur.get("Swap") is not None:
                        size = cur["end"] - cur["start"]
                        if cur["_anon"] and size > best[0]:
                            best = (size, dict(cur))
                    start, end = int(m.group(1), 16), int(m.group(2), 16)
                    cur = {"start": start, "end": end, "_anon": _anon(m),
                           **{k: 0.0 for k in _KB}}
                    seen = cur
                    continue
                if cur is not None:
                    k, _, v = line.partition(":")
                    k = k.strip()
                    if k in cur:
                        cur[k] = _km(v)
        if cur is not None and cur["_anon"]:
            size = cur["end"] - cur["start"]
            if size > best[0]:
                best = (size, dict(cur))
        if best[1] is None:
            return None, None
        v = best[1]
        v.pop("_anon", None)
        return v["start"], v

    def describe(self):
        d = {
            "container": self.container,
            "pid": self.pid,
            "source": self.source,
            "base": hex(self.base) if self.base is not None else None,
            "size_mib": round((self.vma.get("end", 0) - self.vma.get("start", 0)) / 1048576.0, 2),
            "log_size_mib": self.log.get("size_mib"),
            "log_line": self.log.get("line"),
            "sysinfo_line": self.log.get("sysinfo_line"),
            "status": read_status(self.pid),
            "rollup": read_smaps_rollup(self.pid),
        }
        return d


class PoolSampler(threading.Thread):
    """Samples the pool VMA and the host's swap counters on a fixed cadence.

    `Swap:` on the range is the witness; everything else is context that says
    whether the swap counters moved for some other mapping, or not at all.
    """

    def __init__(self, pool, interval_s=0.25):
        threading.Thread.__init__(self, daemon=True)
        self.pool = pool
        self.interval_s = interval_s
        self.samples = []
        self.phase = "start"
        self._stop = threading.Event()
        self._t0 = time.perf_counter()
        self.max_sample_ms = 0.0

    def stop(self):
        self._stop.set()
        self.join(timeout=5)
        return self.samples

    def _t(self):
        return round((time.perf_counter() - self._t0) * 1000.0, 2)

    def _sample(self):
        t = self._t()
        ph = self.phase
        t_s = time.perf_counter()
        vma = read_smaps_vma(self.pool.pid, self.pool.base)
        dt = (time.perf_counter() - t_s) * 1000.0
        self.max_sample_ms = max(self.max_sample_ms, dt)
        s = {"t_ms": t, "phase": ph, "sample_ms": round(dt, 3)}
        if vma:
            for k in ("Rss", "Swap", "SwapPss", "Locked", "AnonHugePages", "Anonymous"):
                s[k] = round(vma.get(k, 0.0), 2)
        else:
            s["err"] = "vma-gone"
        s.update(read_vmstat())
        s.update(read_faults(self.pool.pid))
        mi = read_meminfo()
        s["mem_avail_mib"] = round(mi.get("MemAvailable", 0.0), 1)
        s["swap_free_mib"] = round(mi.get("SwapFree", 0.0), 1)
        s["swap_cached_mib"] = round(mi.get("SwapCached", 0.0), 1)
        s["unevictable_mib"] = round(mi.get("Unevictable", 0.0), 1)
        self.samples.append(s)

    def run(self):
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception as exc:  # never lose the run to one bad read
                self.samples.append({"t_ms": self._t(), "phase": self.phase,
                                     "err": str(exc)})
            self._stop.wait(self.interval_s)
