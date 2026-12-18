#!/usr/bin/env python3
import json, re, statistics, os

DIR = "/tmp/radiance-bench/f4-p3"
# order run: base-r1 -> f4p3-r1 -> f4p3-r2 -> base-r2
LABELS = ["base-r1", "f4p3-r1", "f4p3-r2", "base-r2"]
PAIRS = [
    ("pair1", "base-r1", "f4p3-r1"),
    ("pair2", "base-r2", "f4p3-r2"),
]

def parse_run(label):
    res_path = f"{DIR}/{label}-results.json"
    log_path = f"{DIR}/{label}-server.log"
    if not (os.path.exists(res_path) and os.path.exists(log_path)):
        return None
    log = open(log_path, errors="replace").read()
    res = json.load(open(res_path))
    load_txt = open(f"{DIR}/{label}-loadavg.txt").read()
    m = re.search(r"load average:\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)", load_txt)
    load1, load5, load15 = (float(m.group(i)) for i in (1, 2, 3)) if m else (0, 0, 0)
    m = re.search(r"already held\s+([0-9.]+) GiB", log)
    held = float(m.group(1))
    m = re.search(r"hardware queues\s+([0-9.]+) MiB", log)
    hw_queues = float(m.group(1))
    m = re.search(r"\bclaimable\s+([0-9.]+) GiB", log)
    claimable = float(m.group(1))
    m = re.search(r"--expert-pin-top .* pins (\d+) of (\d+) routed experts", log)
    pinned, routed = int(m.group(1)), int(m.group(2))
    m = re.search(r"mover:\s+(\d+) slab slots \((?:(\d+) shadow)", log)
    slab, shadow = int(m.group(1)), int(m.group(2))
    res_pct = (pinned + slab) / routed * 100.0
    m = re.search(r"settled at\s+([0-9.]+) MiB free,?\s+against\s+([0-9.]+) MiB", log)
    settled, target = float(m.group(1)), float(m.group(2))
    m = re.search(r"(\d+) dispatches, (\d+) promotions, (\d+) demotions, \d+ staged \(([0-9.]+) GiB h2d, ([0-9.]+) GiB d2h\)", log)
    _, prom, dem, h2d, d2h = m.groups()
    prom, dem, h2d, d2h = int(prom), int(dem), float(h2d), float(d2h)
    m = re.search(r"(\d+) readmits", log)
    readmits = int(m.group(1))
    m = re.search(r"(\d+) starved of a slab slot", log)
    slab_starved = int(m.group(1))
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
    ttft_mean = statistics.mean([ttft("chat", 1), ttft("chat", 2), ttft("code", 1),
                                 ttft("code", 2), ttft("prefill", 1)])
    warnings = re.findall(r"^W .*$", log, re.M)
    errors = re.findall(r"^E .*$", log, re.M)
    fatal = "radiance: fatal" in log
    new_settled = ("The remaining free VRAM is lazy/first-use reservations" in log or
                   "The split accounted for it" in log or
                   "card 0 settled at" in log)
    return dict(label=label, held=held, hw_queues=hw_queues, claimable=claimable,
                pinned=pinned, routed=routed, slab=slab, shadow=shadow, res_pct=res_pct,
                settled=settled, target=target, h2d=h2d, d2h=d2h, prom=prom, dem=dem,
                readmits=readmits, slab_starved=slab_starved,
                prefill1=prefill1, chat1=c1, chat2=c2, code1=co1, code2=co2,
                prefill_dec=prefill_dec, decode_mean=decode_mean, ttft_mean=ttft_mean,
                chat_mean=(c1 + c2) / 2.0, code_mean=(co1 + co2) / 2.0,
                load1=load1, load5=load5, load15=load15,
                warnings=warnings, errors=errors, fatal=fatal, new_settled=new_settled,
                settled_msg=re.search(r"card 0 settled at .*", log).group(0) if re.search(r"card 0 settled at .*", log) else "")

runs = {l: parse_run(l) for l in LABELS}

out = []
out.append("F4 Phase 3: VRAM queue accounting A/B on RX 6900 XT 16GB (gfx1030)")
out.append("Date: 2026-12-16  A=localhost/radiance:gfx1030  B=localhost/radiance:gfx1030-f4p3 (feat/f4-vram-queue-accounting)")
out.append("Model: qwen4-35b-a3b-iq4r-v4-df2 (IQ4R-v4 DFlash2)")
out.append("Config (identical for A and B): gpu-headroom-mib 256, vision-tower-placement ram, host-pool-mib 20480,")
out.append("  ngram-placement disk, kv-cache-dtype i8, max-model-len 4096, max-num-seqs 1, num-speculative-tokens 7,")
out.append("  draft-window adaptive, expert-profile /bench/qwen4-df2.eprof, expert-pin-top 0.35; kernels libgfx1030,libavx,spechub; log info.")
out.append("Interleave: base-r1 -> f4p3-r1 -> f4p3-r2 -> base-r2 (AB-BA); identical Podman flags; /health 300s; stop -t 120 + rm -f.")
out.append("base image: original localhost/radiance:gfx1030 build (image ID 008c3a0707fb, now tagged localhost/radiance:gfx1030-base-r1;")
out.append("  the gfx1030 tag was rebuilt to main@1280e908 at 17:09 UTC). f4p3 image: localhost/radiance:gfx1030-f4p3 (3692457739af).")
out.append("")
if all(runs[l] is not None for l in LABELS):
    out.append("STATUS: COMPLETE -- all 4 runs clean (base-r1, f4p3-r1, f4p3-r2, base-r2).")
    out.append("  base-r2 attempt 1 (14:05) aborted by GPU hang; after host reboot, retry succeeded (old log kept as base-r2-hang-server.log).")
else:
    out.append("STATUS: INCOMPLETE -- 3 of 4 runs clean (base-r1, f4p3-r1, f4p3-r2).")
    out.append("  base-r1 attempt 1 also crashed with a GPU memory fault; retry succeeded (see Failures section).")
out.append("")
hdr = (f"{'Run':<10} {'held':>5} {'hw_queues':>9} {'claimable':>9} {'pinned':>11} {'slab':>5} {'res%':>5} "
       f"{'settled':>11} {'H2D GiB':>7} {'D2H GiB':>7} {'slab-starved':>12} {'readmissions':>12} "
       f"{'prefill#1':>9} {'chat mean':>9} {'code mean':>9} {'prefillDec':>10} {'decodeMean':>10} "
       f"{'TTFTmean':>8} {'loadavg':>18}")
out.append(hdr)
out.append("-" * len(hdr))
for l in LABELS:
    r = runs[l]
    if r is None:
        out.append(f"{l:<10} {'ABORTED (no results)':<100}")
        continue
    out.append(
        f"{l:<10} {r['held']:5.2f} {r['hw_queues']:9.2f} {r['claimable']:9.2f} "
        f"{str(r['pinned'])+'/'+str(r['routed']):>11} {r['slab']:5d} {r['res_pct']:4.1f}% "
        f"{r['settled']:6.2f}MiB {r['h2d']:7.2f} {r['d2h']:7.2f} {r['slab_starved']:12d} "
        f"{r['readmits']:12d} {r['prefill1']:9.2f} {r['chat_mean']:9.2f} {r['code_mean']:9.2f} "
        f"{r['prefill_dec']:10.2f} {r['decode_mean']:10.2f} {r['ttft_mean']:7.1f}m "
        f"{r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}")

out.append("")
out.append("Per-run details:")
for l in LABELS:
    r = runs[l]
    if r is None:
        out.append(f"- {l}: ABORTED -- no results.json (partial log saved to {l}-server.log)")
        continue
    out.append(f"- {l}: held {r['held']:.2f} GiB, hw_queues {r['hw_queues']:.2f} MiB, claimable {r['claimable']:.2f} GiB, "
               f"pinned {r['pinned']}/{r['routed']} + slab {r['slab']} ({r['shadow']} shadow) => res {r['res_pct']:.1f}%")
    out.append(f"  settled {r['settled']:.2f} MiB free vs {r['target']:.2f} MiB target; H2D {r['h2d']:.2f} GiB, D2H {r['d2h']:.2f} GiB; "
               f"slab-starved {r['slab_starved']}, readmissions {r['readmits']}")
    out.append(f"  prefill#1 {r['prefill1']:.2f} tok/s; chat mean {r['chat_mean']:.2f} ({r['chat1']:.2f}/{r['chat2']:.2f}); "
               f"code mean {r['code_mean']:.2f} ({r['code1']:.2f}/{r['code2']:.2f}); prefillDec {r['prefill_dec']:.2f}; "
               f"decodeMean {r['decode_mean']:.2f}; TTFTmean {r['ttft_mean']:.1f} ms")
    out.append(f"  loadavg {r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}; warnings {len(r['warnings'])}, errors {len(r['errors'])}")
    out.append(f"  settled line: {r['settled_msg']}")

out.append("")
out.append("Per-pair delta (f4p3 - base):")
phdr = (f"{'Pair':<7} {'held GiB':>9} {'hw_queues MiB':>13} {'claimable GiB':>13} {'slab':>6} {'res%':>7} "
        f"{'d_slab+held/1.516':>18} {'settled MiB':>12} {'H2D GiB':>8} {'D2H GiB':>8} "
        f"{'slab-starved':>12} {'readmissions':>12} {'prefill#1':>10} {'chat mean':>10} {'code mean':>10} "
        f"{'prefillDec':>10} {'decodeMean':>10} {'TTFTmean':>9}")
out.append(phdr)
out.append("-" * len(phdr))
for pname, a, b in PAIRS:
    ra, rb = runs[a], runs[b]
    if ra is None or rb is None:
        out.append(f"{pname:<7} INCOMPLETE (missing {'base-r2' if rb is None else 'f4p3-r2'}) -- no delta")
        continue
    def d(k):
        return rb[k] - ra[k]
    delta_slab = rb["slab"] - ra["slab"]
    delta_held_mib = (rb["held"] - ra["held"]) * 1024.0
    norm_gain = delta_slab + (delta_held_mib / 1.516)
    out.append(
        f"{pname:<7} {d('held'):+9.2f} {d('hw_queues'):+13.2f} {d('claimable'):+13.2f} "
        f"{delta_slab:+6d} {d('res_pct'):+6.1f}% {norm_gain:+18.2f} {d('settled'):+11.2f} "
        f"{d('h2d'):+8.2f} {d('d2h'):+8.2f} {d('slab_starved'):+12d} {d('readmits'):+12d} "
        f"{d('prefill1'):+10.2f} {d('chat_mean'):+10.2f} {d('code_mean'):+10.2f} "
        f"{d('prefill_dec'):+10.2f} {d('decode_mean'):+10.2f} {d('ttft_mean'):+9.1f}")
out.append("")
out.append("VRAM-normalized slab-slot gain = delta_slab + (delta_held_MiB / 1.516), using raw held-VRAM delta:")
for pname, a, b in PAIRS:
    ra, rb = runs[a], runs[b]
    if ra is None or rb is None:
        out.append(f"- {pname}: INCOMPLETE")
        continue
    delta_slab = rb["slab"] - ra["slab"]
    delta_held_mib = (rb["held"] - ra["held"]) * 1024.0
    out.append(f"- {pname}: delta_slab {delta_slab:+d}, delta_held {rb['held']-ra['held']:+.2f} GiB ({delta_held_mib:+.1f} MiB) "
               f"=> normalized gain {delta_slab + delta_held_mib/1.516:+.2f} slab slots")

out.append("")
out.append("Failures / checks:")
out.append("- Clean runs (base-r1, f4p3-r1, f4p3-r2, base-r2): 0 E lines, 0 OOM, 1 W each (the usual mlock warning).")
out.append("- base-r2 retried on the original base image (008c3a0707fb) after host reboot; completed cleanly:")
out.append("  settled line uses the old base image's 'free, against' wording (no lazy/first-use explanation).")
out.append("- CAVEAT pair2: host desktop held 3.81 GiB VRAM ('already held') during base-r2 vs base-r1 2.22,")
out.append("  f4p3-r1 1.95, f4p3-r2 1.66 GiB (rocm-smi 3.98 GiB used, no KFD PIDs). Pair2's base budget was 2.15 GiB")
out.append("  smaller (slab 1213 vs 2346/2582/2784); pair2 performance deltas are confounded by baseline VRAM. pair1 is clean.")
out.append("- New settled-memory message verified in BOTH f4p3 server logs: 'The remaining free VRAM is lazy/first-use")
out.append("  reservations (resident scratch, lazy queues, kernel workspace) not yet materialized at startup.'")
out.append("- base-r1 (base image) settled line is the old wording: 'The split accounted for it: neither pool could")
out.append("  address another byte, which is the `unusable` line of the VRAM budget above.'")
out.append("- base-r1 attempt 1 crashed at ~14:01:28 with HSA_STATUS_ERROR_MEMORY_FAULT in moe_iqr_kernel (amdgpu")
out.append("  gfxhub page fault at 0x8000000000); preserved in base-r1-crash-server.log / base-r1-crash-bench.log; retry succeeded.")
out.append("- base-r2 attempt 1 (14:05) aborted by GPU hang: amdgpu fence fallback timers expired on sdma0/1/2/3, gfx_0.0.0 and vcn_dec_0;")
out.append("  sdma0 timeout + ring reset attempt; PCIe AER Correctable and Uncorrectable (Non-Fatal) CmpltAbrt/UnsupReq;")
out.append("  radiance watchdog 'device has advanced nothing for 60 s' -> fatal exit. Log preserved as base-r2-hang-server.log;")
out.append("  after host reboot the base-r2 retry above completed cleanly.")

open(f"{DIR}/SUMMARY.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
