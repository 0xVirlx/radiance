#!/usr/bin/env python3
import glob, json, math, os, random, re, statistics
from pathlib import Path

DIR = Path("/tmp/radiance-bench/f8-pair2")
PAIRS = [1, 2, 3, 4, 5, 6]
ARMS = ["base-r1", "main"]
CELLS = [("chat", 1), ("chat", 2), ("code", 1), ("code", 2), ("prefill", 1)]

# Student t critical values (two-sided 95%) by df
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 10: 2.228, 11: 2.201}

def quantile(xs, p):
    s = sorted(xs)
    n = len(s)
    if n == 1:
        return s[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])

def med_iqr(xs):
    q1 = quantile(xs, 0.25)
    med = quantile(xs, 0.50)
    q3 = quantile(xs, 0.75)
    return med, q3 - q1, q1, q3

def paired_stats(bs, ms):
    # bs, ms aligned by pair
    diffs = [m - b for b, m in zip(bs, ms)]
    pcts = [100.0 * (m - b) / b for b, m in zip(bs, ms)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    tcrit = T_CRIT_95.get(n - 1, 1.96)
    ci_lo, ci_hi = mean_d - tcrit * se_d, mean_d + tcrit * se_d

    mean_p = statistics.mean(pcts)
    sd_p = statistics.stdev(pcts) if n > 1 else 0.0
    se_p = sd_p / math.sqrt(n) if n > 1 else 0.0
    pci_lo, pci_hi = mean_p - tcrit * se_p, mean_p + tcrit * se_p

    med_d, iqr_d, _, _ = med_iqr(diffs)
    med_p, iqr_p, _, _ = med_iqr(pcts)

    # Exact permutation p-value (2^n sign flips) for mean_d
    exact_ge = 0
    for mask in range(1 << n):
        s = sum(diffs[i] if (mask & (1 << i)) else -diffs[i] for i in range(n))
        if abs(s / n) >= abs(mean_d) - 1e-12:
            exact_ge += 1
    perm_p = exact_ge / (1 << n)

    # Bootstrap 95% CI on median of diffs (deterministic seed)
    rng = random.Random(42)
    boots = []
    boots_p = []
    for _ in range(10000):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(quantile([diffs[i] for i in idx], 0.5))
        boots_p.append(quantile([pcts[i] for i in idx], 0.5))
    b_lo, b_hi = quantile(boots, 0.025), quantile(boots, 0.975)
    bp_lo, bp_hi = quantile(boots_p, 0.025), quantile(boots_p, 0.975)

    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    return {
        "n": n, "diffs": diffs, "pcts": pcts,
        "mean_d": mean_d, "sd_d": sd_d, "se_d": se_d, "ci": (ci_lo, ci_hi),
        "mean_p": mean_p, "sd_p": sd_p, "pci": (pci_lo, pci_hi),
        "med_d": med_d, "iqr_d": iqr_d, "boot_ci": (b_lo, b_hi),
        "med_p": med_p, "iqr_p": iqr_p, "boot_pci": (bp_lo, bp_hi),
        "perm_p": perm_p, "wins": wins, "losses": losses,
    }

def parse_server_log(path):
    txt = path.read_text(errors="replace")
    info = {
        "errors": 0, "warnings": 0, "fault_hits": 0,
        "held_gib": None, "hw_queues_mib": None, "claimable_gib": None,
        "pinned": None, "slab_slots": None, "h2d_gib": None, "d2h_gib": None,
        "slab_starved": None, "readmits": None,
        "xp_planned": None, "xp_hits": None, "xp_total": None, "xp_drops": None, "xp_rests": None,
        "xp_resting_line": None,
    }
    for ln in txt.splitlines():
        if re.match(r"^\S+\s+E\s", ln) or " E rank " in ln or ln.startswith("E "):
            info["errors"] += 1
        if re.match(r"^\S+\s+W\s", ln) or " W rank " in ln or ln.startswith("W "):
            info["warnings"] += 1
        if re.search(r"0x8000000000|gfxhub|ring.*timeout|GPU reset|HSA_STATUS_ERROR|page fault", ln, re.I):
            info["fault_hits"] += 1

    m = re.search(r"(\d+\.\d+)\s*GiB already held", txt)
    if m: info["held_gib"] = float(m.group(1))
    m = re.search(r"hardware queues.*?(\d+\.\d+)\s*MiB", txt)
    if m: info["hw_queues_mib"] = float(m.group(1))
    # Alternative pattern for hw queues
    if info["hw_queues_mib"] is None:
        m = re.search(r"(\d+\.\d+)\s*MiB[^.\n]*hardware queues", txt)
        if m: info["hw_queues_mib"] = float(m.group(1))
    m = re.search(r"(\d+\.\d+)\s*GiB claimable", txt)
    if m: info["claimable_gib"] = float(m.group(1))
    m = re.search(r"(\d+)/(\d+)\s+pinned", txt)
    if m: info["pinned"] = int(m.group(1))
    m = re.search(r"(\d+)\s+slab slots", txt)
    if m: info["slab_slots"] = int(m.group(1))
    m = re.search(r"H2D[:\s]+(\d+\.\d+)\s*GiB", txt)
    if m: info["h2d_gib"] = float(m.group(1))
    m = re.search(r"D2H[:\s]+(\d+\.\d+)\s*GiB", txt)
    if m: info["d2h_gib"] = float(m.group(1))
    m = re.search(r"(\d+)\s+slab-starved", txt)
    if m: info["slab_starved"] = int(m.group(1))
    m = re.search(r"(\d+)\s+readmit", txt)
    if m: info["readmits"] = int(m.group(1))
    m = re.search(r"expert prefetch:\s*(\d+)\s+copies planned,\s*(\d+)\s+of\s+(\d+).*?(\d+)\s+requests dropped.*?(\d+)\s+rests", txt)
    if m:
        info["xp_planned"] = int(m.group(1))
        info["xp_hits"] = int(m.group(2))
        info["xp_total"] = int(m.group(3))
        info["xp_drops"] = int(m.group(4))
        info["xp_rests"] = int(m.group(5))
    m = re.search(r"(expert prefetch resting:.*)", txt)
    if m:
        info["xp_resting_line"] = m.group(1).strip()
    return info

def parse_sysinfo(path):
    txt = path.read_text(errors="replace")
    vrams = re.findall(r"=== vram_used_bytes (before|after) .*?===\n(\d+)", txt)
    res = {}
    for k, v in vrams:
        res[f"vram_{k}_gib"] = int(v) / (1024**3)
    return res

data = {}
logs = {}
sysinfo = {}
dmesg_faults = 0

for p in PAIRS:
    for arm in ARMS:
        rid = f"p{p}-{arm}"
        with open(DIR / f"{rid}-results.json") as f:
            data[(p, arm)] = json.load(f)
        logs[(p, arm)] = parse_server_log(DIR / f"{rid}-server.log")
        sysinfo[(p, arm)] = parse_sysinfo(DIR / f"{rid}-sysinfo.txt")
        peak_f = DIR / f"{rid}-peak-temp.txt"
        sysinfo[(p, arm)]["peak_junc"] = float(peak_f.read_text().strip()) if peak_f.exists() else None
        dm = (DIR / f"{rid}-dmesg-tail.log").read_text(errors="replace")
        hits = re.findall(r"0x8000000000|gfxhub|ring.*timeout|GPU reset|HSA_STATUS_ERROR|page fault", dm, re.I)
        dmesg_faults += len(hits)

print("=== STABILITY & SAFETY ===")
tot_e = sum(v["errors"] for v in logs.values())
tot_w = sum(v["warnings"] for v in logs.values())
tot_f = sum(v["fault_hits"] for v in logs.values())
max_junc = max(v["peak_junc"] for v in sysinfo.values() if v["peak_junc"] is not None)
print(f"Arms: 12/12 | Server E lines: {tot_e} | Server W lines: {tot_w} | Server fault hits: {tot_f} | dmesg fault hits: {dmesg_faults} | Max peak junction: {max_junc:.1f} C")

print("\n=== PER-ARM STRUCTURAL & SYSTEM OVERVIEW ===")
hdr = f"{'RunID':<12} {'VRAM_b':>6} {'held':>5} {'slab':>5} {'pin':>5} {'starv':>6} {'readm':>6} {'xpPlan':>7} {'xpDrop':>6} {'rests':>5} {'peakC':>5} {'decMean':>7} {'pref#1':>8} {'TTFT':>6}"
print(hdr)
print("-" * len(hdr))
for p in PAIRS:
    for arm in ARMS:
        rid = f"p{p}-{arm}"
        d = data[(p, arm)]
        l = logs[(p, arm)]
        s = sysinfo[(p, arm)]
        decs = [t["server_timings"]["predicted_per_second"] for t in d["tests"]]
        ttfts = [t["server_timings"]["ttft_ms"] for t in d["tests"]]
        pref1 = [t["server_timings"]["prompt_per_second"] for t in d["tests"] if t["name"] == "prefill"][0]
        print(f"{rid:<12} {s.get('vram_before_gib',0):6.2f} {str(l['held_gib'] or '-'):>5} {str(l['slab_slots'] if l['slab_slots'] is not None else '-'):>5} {str(l['pinned'] or '-'):>5} {str(l['slab_starved'] if l['slab_starved'] is not None else '-'):>6} {str(l['readmits'] if l['readmits'] is not None else '-'):>6} {str(l['xp_planned'] or '-'):>7} {str(l['xp_drops'] if l['xp_drops'] is not None else '-'):>6} {str(l['xp_rests'] if l['xp_rests'] is not None else '-'):>5} {s['peak_junc']:5.1f} {statistics.mean(decs):7.2f} {pref1:8.2f} {statistics.mean(ttfts):6.1f}")

def extract_cell(p, arm, name, rep, metric):
    for t in data[(p, arm)]["tests"]:
        if t["name"] == name and t["rep"] == rep:
            if metric == "decode_srv": return t["server_timings"]["predicted_per_second"]
            if metric == "decode_cli": return t["client_decode_tok_s"]
            if metric == "prefill": return t["server_timings"]["prompt_per_second"]
            if metric == "ttft": return t["server_timings"]["ttft_ms"]
            if metric == "steps": return t["metrics_delta"].get("radiance:engine_steps_total", 0)
            if metric == "acc_pct":
                dt = t["metrics_delta"].get("radiance:draft_tokens_total", 0)
                da = t["metrics_delta"].get("radiance:draft_accepted_total", 0)
                return 100.0 * da / dt if dt else 0.0
    raise KeyError((p, arm, name, rep, metric))

print("\n=== PER-CELL DECODE (server predicted_per_second, tok/s) — ALL 6 PAIRS (N=6) ===")
print(f"{'Cell':<12} {'base med(IQR)':<18} {'main med(IQR)':<18} {'med Δ (IQR)':<18} {'mean Δ [95% t-CI]':<26} {'mean %Δ [95% t-CI]':<24} {'W/L':<5} {'perm-p'}")
print("-" * 130)
for name, rep in CELLS:
    bs = [extract_cell(p, "base-r1", name, rep, "decode_srv") for p in PAIRS]
    ms = [extract_cell(p, "main", name, rep, "decode_srv") for p in PAIRS]
    bm, bi, _, _ = med_iqr(bs)
    mm, mi, _, _ = med_iqr(ms)
    ps = paired_stats(bs, ms)
    print(f"{name+'#'+str(rep):<12} {bm:6.2f} ({bi:5.2f})     {mm:6.2f} ({mi:5.2f})     {ps['med_d']:+6.2f} ({ps['iqr_d']:5.2f})     {ps['mean_d']:+6.2f} [{ps['ci'][0]:+6.2f},{ps['ci'][1]:+6.2f}]  {ps['mean_p']:+5.2f}% [{ps['pci'][0]:+5.2f},{ps['pci'][1]:+5.2f}%]  {ps['wins']}/{ps['losses']}   {ps['perm_p']:.4f}")

# Aggregates per arm
aggs = {
    "chat_mean": lambda p, arm: statistics.mean([extract_cell(p, arm, "chat", r, "decode_srv") for r in (1, 2)]),
    "code_mean": lambda p, arm: statistics.mean([extract_cell(p, arm, "code", r, "decode_srv") for r in (1, 2)]),
    "prefillDec": lambda p, arm: extract_cell(p, arm, "prefill", 1, "decode_srv"),
    "decodeMean": lambda p, arm: statistics.mean([extract_cell(p, arm, n, r, "decode_srv") for n, r in CELLS]),
    "decodeMean_cli": lambda p, arm: statistics.mean([extract_cell(p, arm, n, r, "decode_cli") for n, r in CELLS]),
    "prefill#1_toks": lambda p, arm: extract_cell(p, arm, "prefill", 1, "prefill"),
    "TTFTmean_ms": lambda p, arm: statistics.mean([extract_cell(p, arm, n, r, "ttft") for n, r in CELLS]),
}

print("\n=== AGGREGATES — ALL 6 PAIRS (N=6) ===")
print(f"{'Metric':<16} {'base med(IQR)':<18} {'main med(IQR)':<18} {'med Δ (IQR)':<18} {'mean Δ [95% t-CI]':<26} {'mean %Δ [95% t-CI]':<24} {'W/L':<5} {'perm-p'}")
print("-" * 134)
for k, fn in aggs.items():
    bs = [fn(p, "base-r1") for p in PAIRS]
    ms = [fn(p, "main") for p in PAIRS]
    bm, bi, _, _ = med_iqr(bs)
    mm, mi, _, _ = med_iqr(ms)
    ps = paired_stats(bs, ms)
    print(f"{k:<16} {bm:7.2f} ({bi:5.2f})    {mm:7.2f} ({mi:5.2f})    {ps['med_d']:+7.2f} ({ps['iqr_d']:5.2f})    {ps['mean_d']:+6.2f} [{ps['ci'][0]:+6.2f},{ps['ci'][1]:+6.2f}]  {ps['mean_p']:+5.2f}% [{ps['pci'][0]:+5.2f},{ps['pci'][1]:+5.2f}%]  {ps['wins']}/{ps['losses']}   {ps['perm_p']:.4f}")

print("\n=== PER-PAIR DECODE DETAIL (decodeMean & per-cell Δ = main - base-r1) ===")
print(f"{'Pair':<6} {'Order':<6} {'VRAM_b(A/B)':<14} {'held(A/B)':<12} {'slab(A/B)':<12} {'chat#1 Δ':>9} {'chat#2 Δ':>9} {'code#1 Δ':>9} {'code#2 Δ':>9} {'pref#1 Δ':>9} {'decMean Δ':>10} {'decMean %Δ':>11}")
orders = {1: "AB", 2: "BA", 3: "BA", 4: "AB", 5: "AB", 6: "BA"}
for p in PAIRS:
    vb_a = sysinfo[(p, "base-r1")].get("vram_before_gib", 0)
    vb_b = sysinfo[(p, "main")].get("vram_before_gib", 0)
    ha = logs[(p, "base-r1")]["held_gib"]
    hb = logs[(p, "main")]["held_gib"]
    sa = logs[(p, "base-r1")]["slab_slots"]
    sb = logs[(p, "main")]["slab_slots"]
    c_ds = [extract_cell(p, "main", n, r, "decode_srv") - extract_cell(p, "base-r1", n, r, "decode_srv") for n, r in CELLS]
    dm_a = aggs["decodeMean"](p, "base-r1")
    dm_b = aggs["decodeMean"](p, "main")
    dm_d = dm_b - dm_a
    dm_p = 100.0 * dm_d / dm_a
    print(f"p{p:<5} {orders[p]:<6} {vb_a:4.2f}/{vb_b:4.2f}     {str(ha):>4}/{str(hb):<4}   {str(sa):>4}/{str(sb):<4}   {c_ds[0]:+9.2f} {c_ds[1]:+9.2f} {c_ds[2]:+9.2f} {c_ds[3]:+9.2f} {c_ds[4]:+9.2f} {dm_d:+10.2f} {dm_p:+10.2f}%")

print("\n=== SUBGROUP CHECK: HIGH/TRANSITION BASAL (p1-p3) vs LOW BASAL (p4-p6) ===")
for grp_name, plist in [("p1-p3 (VRAM 2.6-4.2 GiB)", [1,2,3]), ("p4-p6 (VRAM 1.6-2.3 GiB)", [4,5,6])]:
    print(f"-- {grp_name} --")
    for k in ["chat_mean", "code_mean", "prefillDec", "decodeMean", "prefill#1_toks", "TTFTmean_ms"]:
        fn = aggs[k]
        bs = [fn(p, "base-r1") for p in plist]
        ms = [fn(p, "main") for p in plist]
        bm, bi, _, _ = med_iqr(bs)
        mm, mi, _, _ = med_iqr(ms)
        ps = paired_stats(bs, ms)
        print(f"  {k:<16} base={bm:7.2f} main={mm:7.2f} meanΔ={ps['mean_d']:+6.2f} ({ps['mean_p']:+5.2f}%) medΔ={ps['med_d']:+6.2f} W/L={ps['wins']}/{ps['losses']}")

print("\n=== PREFILL & TTFT PER-CELL (ALL 6 PAIRS) ===")
for metric_label, metric_key in [("PREFILL tok/s", "prefill"), ("TTFT ms", "ttft"), ("DRAFT ACC %", "acc_pct"), ("STEPS", "steps")]:
    print(f"-- {metric_label} --")
    for name, rep in CELLS:
        bs = [extract_cell(p, "base-r1", name, rep, metric_key) for p in PAIRS]
        ms = [extract_cell(p, "main", name, rep, metric_key) for p in PAIRS]
        bm, bi, _, _ = med_iqr(bs)
        mm, mi, _, _ = med_iqr(ms)
        ps = paired_stats(bs, ms)
        print(f"  {name+'#'+str(rep):<10} base={bm:7.2f}({bi:5.2f}) main={mm:7.2f}({mi:5.2f}) medΔ={ps['med_d']:+7.2f} mean%Δ={ps['mean_p']:+6.2f}% [{ps['pci'][0]:+5.2f},{ps['pci'][1]:+5.2f}%] W/L={ps['wins']}/{ps['losses']} p={ps['perm_p']:.4f}")
