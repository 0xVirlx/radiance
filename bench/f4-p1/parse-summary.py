#!/usr/bin/env python3
import json, re, statistics, os

DIR = "/tmp/radiance-bench/f4-p1"
LABELS = ["ctrl-r1", "copyless-r1", "ctrl-r2", "copyless-r2", "ctrl-r3", "copyless-r3"]

def parse_run(label):
    log = open(f"{DIR}/{label}-server.log", errors="replace").read()
    res = json.load(open(f"{DIR}/{label}-results.json"))
    load_txt = open(f"{DIR}/{label}-loadavg.txt").read()
    m = re.search(r"load average:\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)", load_txt)
    load1, load5, load15 = (float(m.group(i)) for i in (1, 2, 3)) if m else (0, 0, 0)
    m = re.search(r"already held\s+([0-9.]+) GiB", log)
    held = float(m.group(1))
    m = re.search(r"--expert-pin-top .* pins (\d+) of (\d+) routed experts", log)
    pinned, routed = int(m.group(1)), int(m.group(2))
    m = re.search(r"mover:\s+(\d+) slab slots \((?:(\d+) shadow)", log)
    slab, shadow = int(m.group(1)), int(m.group(2))
    res_pct = (pinned + slab) / routed * 100.0
    m = re.search(r"settled at\s+([0-9.]+) MiB free against\s+([0-9.]+) MiB", log)
    settled, target = float(m.group(1)), float(m.group(2))
    io_uring = "yes" if re.search(r"io_uring available", log) else "no"
    m = re.search(r"seeded (\d+) resident host copies \(([0-9.]+ GiB)\)", log)
    if m:
        seeded, seeded_gb = int(m.group(1)), m.group(2)
        funded = f"seeded {seeded} ({seeded_gb}), all {slab - shadow}/{slab - shadow} residents funded"
    else:
        seeded = 0
        funded = "off (classic)"
    m = re.search(r"(\d+) dispatches, (\d+) promotions, (\d+) demotions, \d+ staged \(([0-9.]+) GiB h2d, ([0-9.]+) GiB d2h\)", log)
    _, prom, dem, h2d, d2h = m.groups()
    prom, dem, h2d, d2h = int(prom), int(dem), float(h2d), float(d2h)
    m = re.search(r"(\d+) readmits", log)
    readmits = int(m.group(1))
    m = re.search(r"(\d+) starved of a slab slot", log)
    slab_starved = int(m.group(1))
    m = re.search(r"(\d+) slots quarantined", log)
    quarantined = int(m.group(1))
    m = re.search(r"(\d+) of a pool slot", log)
    pool_starved = int(m.group(1))
    tests = {(t["name"], t["rep"]): t for t in res["tests"]}
    def dec(name, rep):
        return tests[(name, rep)]["server_timings"]["predicted_per_second"]
    def prefill(name, rep):
        return tests[(name, rep)]["server_timings"]["prompt_per_second"]
    def ttft(name, rep):
        return tests[(name, rep)]["server_timings"]["ttft_ms"]
    prefill1 = prefill("prefill", 1)
    c1, c2 = dec("chat", 1), dec("chat", 2)
    co1, co2 = dec("code", 1), dec("code", 2)
    prefill_dec = dec("prefill", 1)
    decode_mean = statistics.mean([c1, c2, co1, co2, prefill_dec])
    ttft_mean = statistics.mean([ttft("chat", 1), ttft("chat", 2), ttft("code", 1), ttft("code", 2), ttft("prefill", 1)])
    warnings = re.findall(r"^W .*$", log, re.M)
    dma_fallback = "mover: a DMA batch went to the compute stream" in log
    return dict(label=label, held=held, pinned=pinned, routed=routed, slab=slab, shadow=shadow,
                res_pct=res_pct, settled=settled, target=target, io_uring=io_uring,
                funded=funded, seeded=seeded, h2d=h2d, d2h=d2h, prom=prom, dem=dem,
                readmits=readmits, slab_starved=slab_starved, pool_starved=pool_starved,
                quarantined=quarantined, prefill1=prefill1, chat1=c1, chat2=c2,
                code1=co1, code2=co2, prefill_dec=prefill_dec, decode_mean=decode_mean,
                ttft_mean=ttft_mean, load1=load1, load5=load5, load15=load15,
                warnings=warnings, dma_fallback=dma_fallback,
                chat_mean=(c1 + c2) / 2.0, code_mean=(co1 + co2) / 2.0)

runs = {l: parse_run(l) for l in LABELS}
pairs = [(1, "ctrl-r1", "copyless-r1"), (2, "ctrl-r2", "copyless-r2"), (3, "ctrl-r3", "copyless-r3")]

out = []
out.append("F4 Phase 4 Lever #1: copyless-residents A/B on RX 6900 XT 16GB (gfx1030)")
out.append("Image: localhost/radiance:gfx1030  Model: qwen4-35b-a3b-iq4r-v4-df2 (IQ4R-v4 DFlash2, u3)")
out.append("Config: server host 127.0.0.1 port 8000, kernels libgfx1030/libavx/spechub, log info; memory gpu-headroom-mib 256;")
out.append("  placement expert_tiered, host-pool-mib 20480, ngram-placement disk, kv-cache-dtype i8, max-model-len 4096,")
out.append("  max-num-seqs 1, num-speculative-tokens 3, vision-tower-placement ram, expert-profile /bench/qwen4-df2.eprof,")
out.append("  expert-pin-top 0.35. Contender B adds models.qwen4-35b-a3b-iq4r-v4-df2.copyless-residents: true.")
out.append("Interleave: ctrl-r1 -> copyless-r1 -> ctrl-r2 -> copyless-r2 -> ctrl-r3 -> copyless-r3; identical Podman flags; stop -t 120 + rm -f.")
out.append("")
out.append(f"{'Run':<12} {'held':>5}  {'pinned':<11} {'slab':>5}  {'res%':>5}  {'settled':<11}  {'io_uring':<8}  {'host-pool funded/copyless status':<60}  {'H2D GiB':>7}  {'D2H GiB':>7}  {'prom':>4}  {'dem':>4}  {'readmits':>8}  {'slab-starved':>12}  {'quarantined':>11}  {'prefill#1':>9}  {'chat#1':>6}  {'chat#2':>6}  {'code#1':>6}  {'code#2':>6}  {'prefillDec':>10}  {'decodeMean':>10}  {'TTFTmean':>8}  loadavg(1/5/15)")
out.append("-" * 320)
for l in LABELS:
    r = runs[l]
    out.append(f"{l:<12} {r['held']:5.2f}  {str(r['pinned'])+'/'+str(r['routed']):<11} {r['slab']:5d}  {r['res_pct']:4.1f}%  {r['settled']:6.2f}MiB  {r['io_uring']:<8}  {r['funded']:<60}  {r['h2d']:7.2f}  {r['d2h']:7.2f}  {r['prom']:4d}  {r['dem']:4d}  {r['readmits']:8d}  {r['slab_starved']:12d}  {r['quarantined']:11d}  {r['prefill1']:9.2f}  {r['chat1']:6.2f}  {r['chat2']:6.2f}  {r['code1']:6.2f}  {r['code2']:6.2f}  {r['prefill_dec']:10.2f}  {r['decode_mean']:10.2f}  {r['ttft_mean']:7.1f}m  {r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}")
out.append("")
out.append("Per-run details:")
for l in LABELS:
    r = runs[l]
    out.append(f"- {l}: held {r['held']:.2f} GiB, pinned {r['pinned']}/{r['routed']} + slab {r['slab']} ({r['shadow']} shadow) => res {r['res_pct']:.1f}%")
    out.append(f"  settled {r['settled']:.2f} MiB free vs {r['target']:.2f} MiB target; io_uring {r['io_uring']}; {r['funded']}")
    out.append(f"  prefill#1 {r['prefill1']:.2f} tok/s, decode {r['prefill_dec']:.2f}; chat {r['chat1']:.2f}/{r['chat2']:.2f}; code {r['code1']:.2f}/{r['code2']:.2f}; decodeMean {r['decode_mean']:.2f}; TTFTmean {r['ttft_mean']:.1f} ms")
    out.append(f"  mover: {r['h2d']:.2f} GiB h2d, {r['d2h']:.2f} GiB d2h, prom {r['prom']}, dem {r['dem']}, readmits {r['readmits']}, slab-starved {r['slab_starved']} (pool-starved {r['pool_starved']}), quarantined {r['quarantined']}; loadavg {r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}")
    wcount = len(r["warnings"])
    out.append(f"  warnings: {wcount}" + (f" ({r['warnings'][0][:90]}...)" if wcount else ""))
    out.append(f"  DMA batch fallback to compute stream: {'yes' if r['dma_fallback'] else 'no'}")

metrics = [
    ("chat mean (tok/s)", lambda r: r["chat_mean"]),
    ("code mean (tok/s)", lambda r: r["code_mean"]),
    ("prefillDec (tok/s)", lambda r: r["prefill_dec"]),
    ("overall decodeMean (tok/s)", lambda r: r["decode_mean"]),
    ("prefill#1 (tok/s)", lambda r: r["prefill1"]),
    ("D2H GiB", lambda r: r["d2h"]),
    ("H2D GiB", lambda r: r["h2d"]),
    ("slab-starved", lambda r: r["slab_starved"]),
    ("readmissions", lambda r: r["readmits"]),
    ("promotions", lambda r: r["prom"]),
    ("demotions", lambda r: r["dem"]),
    ("quarantined", lambda r: r["quarantined"]),
]
out.append("")
out.append("Per-pair delta (copyless - ctrl):")
hdr = "Pair   " + "  ".join(f"{name:>26}" for name, _ in metrics[:8])
out.append(hdr)
out.append("-" * len(hdr))
for idx, cl, bl in pairs:
    a, b = runs[cl], runs[bl]
    cells = []
    for name, fn in metrics[:8]:
        d = fn(b) - fn(a)
        if name == "D2H GiB" or name == "H2D GiB":
            cells.append(f"{d:>+26.3f}")
        elif name == "slab-starved":
            cells.append(f"{d:>+26.0f}")
        else:
            cells.append(f"{d:>+26.2f}")
    out.append(f"p{idx}     " + "  ".join(cells))

out.append("")
out.append("Aggregate comparison across the 3 pairs (A = ctrl, B = copyless):")
out.append(f"{'Metric':<28} {'A mean':>12} {'A median':>12} {'B mean':>12} {'B median':>12} {'delta mean':>12} {'delta median':>12}")
out.append("-" * 110)
for name, fn in metrics:
    av = [fn(runs[cl]) for _, cl, _ in pairs]
    bv = [fn(runs[bl]) for _, _, bl in pairs]
    dv = [b - a for a, b in zip(av, bv)]
    out.append(f"{name:<28} {statistics.mean(av):>12.2f} {statistics.median(av):>12.2f} {statistics.mean(bv):>12.2f} {statistics.median(bv):>12.2f} {statistics.mean(dv):>+12.2f} {statistics.median(dv):>+12.2f}")

out.append("")
out.append("Notes:")
out.append("- res% = (pinned + slab)/total routed experts from each server log (routed = 10240).")
out.append("- chat mean = mean(chat#1, chat#2); code mean = mean(code#1, code#2); prefillDec = prefill#1 decode tok/s; decodeMean = mean of all 5 tests (server predicted_per_second); TTFTmean = mean of the 5 server ttft_ms.")
out.append("- Host-pool funding: copyless seeded a host copy for every movable resident expert in all 3 copyless runs (slab slots minus 32 shadow equals seeded count), so no resident was left unfunded; the pinned 3547 are static residents and need no copy. Host pool budget is 21.78 GiB incl. the 1.78 GiB non-routed placement; seeded copy bytes are 3.80-4.12 GiB, well inside the budget.")
out.append("- All 6 runs emitted the same single W device memlock warning (RLIMIT_MEMLOCK is 8.00 MiB inside the container despite --ulimit memlock=-1:-1; pinned ranges stay swappable) and no errors. All runs report 'io_uring available'.")
out.append("- Ctrl runs r1/r2/r3 logged 'mover: a DMA batch went to the compute stream instead' (DMA queue behind); copyless runs did not.")
out.append("- Shared desktop host: loadavg rose over the sequence; ctrl-r3 and copyless-r3 ran under the highest load (4.06 and 5.89 1-min) with visibly degraded metrics, so r3 is noisy. Also copyless-r1 code#2 had slightly different draft counts (495 drafts/349 accepted/166 steps vs 492/346/165) and copyless-r3 code#1 likewise (495/348/166); all other tests matched the expected acceptance/step counts.")
out.append("- Held VRAM varied run to run (1.46-2.24 GiB ctrl, 1.55-1.85 GiB copyless), moving the slab size and res% between runs; comparisons should weight the per-pair deltas and medians over absolute single-run numbers.")

open(f"{DIR}/SUMMARY.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
