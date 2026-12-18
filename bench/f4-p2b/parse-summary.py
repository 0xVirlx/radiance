#!/usr/bin/env python3
import json, re, statistics

DIR = "/tmp/radiance-bench/f4-p2b"
# Always (pair, u3-fixed label, u7-adapt label) so the delta is b - a.
# Run order alternated: pair1 u3 first, pair2 u7 first (reversed), pair3 u3 first.
PAIRS = [
    ("pair1", "u3-fixed-r1", "u7-adapt-r1"),
    ("pair2", "u3-fixed-r2", "u7-adapt-r2"),
    ("pair3", "u3-fixed-r3", "u7-adapt-r3"),
]
LABELS = ["u3-fixed-r1", "u7-adapt-r1", "u7-adapt-r2",
          "u3-fixed-r2", "u3-fixed-r3", "u7-adapt-r3"]

def parse_run(label):
    log = open(f"{DIR}/{label}-server.log", errors="replace").read()
    res = json.load(open(f"{DIR}/{label}-results.json"))
    load_txt = open(f"{DIR}/{label}-loadavg.txt").read()
    m = re.search(r"load average:\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)", load_txt)
    load1, load5, load15 = (float(m.group(i)) for i in (1, 2, 3)) if m else (0, 0, 0)
    m = re.search(r"Mem:\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)", load_txt)
    host_avail_mib = int(m.group(1)) if m else -1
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
    m = re.search(r"--draft-window\s+adaptive", log)
    dw = "adaptive" if m else "fixed"
    m = re.search(r"speculation: 'dflash2' proposes (\d+) token", log)
    n_spec = int(m.group(1)) if m else -1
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
    def sa(names):
        steps = acc = drafts = 0
        for name, rep in names:
            md = tests[(name, rep)]["metrics_delta"]
            steps += int(round(md.get("radiance:engine_steps_total", 0)))
            acc += int(round(md.get("radiance:draft_accepted_total", 0)))
            drafts += int(round(md.get("radiance:draft_tokens_total", 0)))
        return steps, acc, drafts
    chat_sa = sa([("chat", 1), ("chat", 2)])
    code_sa = sa([("code", 1), ("code", 2)])
    prefill_sa = sa([("prefill", 1)])
    warnings = re.findall(r"^W .*$", log, re.M)
    errors = re.findall(r"^E .*$", log, re.M)
    dma_fallback = "mover: a DMA batch went to the compute stream" in log
    return dict(label=label, held=held, pinned=pinned, routed=routed, slab=slab, shadow=shadow,
                res_pct=res_pct, settled=settled, target=target, io_uring=io_uring,
                draft_window=dw, n_spec=n_spec,
                prefill1=prefill1, chat1=c1, chat2=c2, code1=co1, code2=co2,
                prefill_dec=prefill_dec, decode_mean=decode_mean, ttft_mean=ttft_mean,
                chat_sa=chat_sa, code_sa=code_sa, prefill_sa=prefill_sa,
                load1=load1, load5=load5, load15=load15, host_avail=host_avail_mib,
                warnings=warnings, errors=errors, dma_fallback=dma_fallback,
                chat_mean=(c1 + c2) / 2.0, code_mean=(co1 + co2) / 2.0)

runs = {l: parse_run(l) for l in LABELS}

def fmt_sa(sa):
    steps, acc, drafts = sa
    return f"{steps} st {acc}/{drafts}"

out = []
out.append("F4 Phase 2b confirmatory 3-pair interleaved A/B: u3-fixed vs u7-adapt (DFlash2 spec depth + adaptive window)")
out.append("Date: 2026-12-16  Image: localhost/radiance:gfx1030  Model: qwen4-35b-a3b-iq4r-v4-df2 (IQ4R-v4 DFlash2)")
out.append("Contenders (identical daily config + pin 0.35):")
out.append("  A u3-fixed: num-speculative-tokens 3 (fixed default draft-window)")
out.append("  B u7-adapt: num-speculative-tokens 7, draft-window: adaptive")
out.append("Settings: gpu-headroom-mib 256, vision-tower-placement ram, host-pool-mib 20480, ngram-placement disk,")
out.append("  kv-cache-dtype i8, max-model-len 4096, max-num-seqs 1, expert-profile /bench/qwen4-df2.eprof,")
out.append("  expert-pin-top 0.35; kernels libgfx1030,libavx,spechub; log info; no api-key-env.")
out.append("Interleave (start order alternated on pair 2):")
out.append("  pair1 u3-fixed-r1 -> u7-adapt-r1;  pair2 u7-adapt-r2 -> u3-fixed-r2;  pair3 u3-fixed-r3 -> u7-adapt-r3.")
out.append("  Identical Podman flags; /health wait 300 s; stop -t 120 + rm -f after every run.")
out.append("")
hdr = (f"{'Run':<12} {'held':>5}  {'res%':>5}  {'settled':<10}  {'io_uring':<8}  "
       f"{'prefill#1':>9}  {'chat#1':>7}  {'chat#2':>7}  {'code#1':>7}  {'code#2':>7}  "
       f"{'prefillDec':>10}  {'decodeMean':>10}  {'TTFTmean':>8}  "
       f"{'chat steps/acc':<18}  {'code steps/acc':<18}  {'prefillDec steps/acc':<20}  loadavg(1/5/15)")
out.append(hdr)
out.append("-" * len(hdr))
for l in LABELS:
    r = runs[l]
    out.append(
        f"{l:<12} {r['held']:5.2f}  {r['res_pct']:4.1f}%  {r['settled']:6.2f}MiB  {r['io_uring']:<8}  "
        f"{r['prefill1']:9.2f}  {r['chat1']:7.2f}  {r['chat2']:7.2f}  "
        f"{r['code1']:7.2f}  {r['code2']:7.2f}  {r['prefill_dec']:10.2f}  {r['decode_mean']:10.2f}  "
        f"{r['ttft_mean']:7.1f}m  "
        f"{fmt_sa(r['chat_sa']):<18}  {fmt_sa(r['code_sa']):<18}  {fmt_sa(r['prefill_sa']):<20}  "
        f"{r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}")

out.append("")
out.append("Per-run details:")
for l in LABELS:
    r = runs[l]
    out.append(f"- {l}: held {r['held']:.2f} GiB, pinned {r['pinned']}/{r['routed']} + slab {r['slab']} ({r['shadow']} shadow) => res {r['res_pct']:.1f}%")
    out.append(f"  settled {r['settled']:.2f} MiB free vs {r['target']:.2f} MiB target; io_uring {r['io_uring']}; draft-window {r['draft_window']} (speculation depth {r['n_spec']}); host MemAvailable {r['host_avail']} MiB")
    out.append(f"  prefill#1 {r['prefill1']:.2f} tok/s; decode {r['prefill_dec']:.2f}; chat {r['chat1']:.2f}/{r['chat2']:.2f}; code {r['code1']:.2f}/{r['code2']:.2f}; decodeMean {r['decode_mean']:.2f}; TTFTmean {r['ttft_mean']:.1f} ms")
    out.append(f"  chat {fmt_sa(r['chat_sa'])}, code {fmt_sa(r['code_sa'])}, prefillDec {fmt_sa(r['prefill_sa'])} (steps, accepted/drafts)")
    out.append(f"  loadavg {r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}; warnings {len(r['warnings'])}, errors {len(r['errors'])}; DMA batch fallback to compute stream: {'yes' if r['dma_fallback'] else 'no'}")

def delta(a, b, fn):  # b (u7-adapt) - a (u3-fixed)
    return fn(runs[b]) - fn(runs[a])

out.append("")
out.append("Per-pair delta (u7-adapt - u3-fixed); pair 2 ran u7 first, pair 1/3 ran u3 first.")
head = (f"{'Pair':<7} {'held GiB':>9} {'res%':>7} {'settled MiB':>12} {'prefill#1':>10} "
        f"{'chat mean':>10} {'code mean':>10} {'prefillDec':>11} {'decodeMean':>11} "
        f"{'TTFTmean':>9} {'chat steps':>11} {'code steps':>11} {'prefillDec st':>14}")
out.append(head)
out.append("-" * len(head))
for pname, a, b in PAIRS:
    r = runs
    out.append(
        f"{pname:<7} {delta(a,b,lambda x:x['held']):+9.2f} {delta(a,b,lambda x:x['res_pct']):+6.1f}% "
        f"{delta(a,b,lambda x:x['settled']):+11.2f} {delta(a,b,lambda x:x['prefill1']):+10.2f} "
        f"{delta(a,b,lambda x:x['chat_mean']):+10.2f} {delta(a,b,lambda x:x['code_mean']):+10.2f} "
        f"{delta(a,b,lambda x:x['prefill_dec']):+11.2f} {delta(a,b,lambda x:x['decode_mean']):+11.2f} "
        f"{delta(a,b,lambda x:x['ttft_mean']):+9.1f} "
        f"{delta(a,b,lambda x:x['chat_sa'][0]):+11.0f} {delta(a,b,lambda x:x['code_sa'][0]):+11.0f} "
        f"{delta(a,b,lambda x:x['prefill_sa'][0]):+14.0f}")
out.append("Held VRAM check per pair (absolute): " + "; ".join(
    f"{p}: u3 {runs[a]['held']:.2f} vs u7 {runs[b]['held']:.2f} (d {delta(a,b,lambda x:x['held']):+.2f} GiB)"
    for p, a, b in PAIRS))
out.append("Settled free check per pair (absolute): " + "; ".join(
    f"{p}: u3 {runs[a]['settled']:.2f} vs u7 {runs[b]['settled']:.2f} MiB"
    for p, a, b in PAIRS))

u3 = [runs[a] for p, a, b in PAIRS]
u7 = [runs[b] for p, a, b in PAIRS]
metrics = [
    ("chat mean (tok/s)", "chat_mean"),
    ("code mean (tok/s)", "code_mean"),
    ("prefillDec (tok/s)", "prefill_dec"),
    ("overall decodeMean (tok/s)", "decode_mean"),
    ("TTFTmean (ms)", "ttft_mean"),
    ("prefill#1 (tok/s)", "prefill1"),
]
out.append("")
out.append("Aggregate comparison across the 3 pairs (mean and median of each contender; deltas u7 - u3):")
head = (f"{'Metric':<28} {'u3 mean':>9} {'u3 med':>9} {'u7 mean':>9} {'u7 med':>9} "
        f"{'d(mean)':>10} {'d(median)':>10} {'pair d1':>9} {'pair d2':>9} {'pair d3':>9} "
        f"{'mean pair d':>12} {'med pair d':>11}")
out.append(head)
out.append("-" * len(head))
for name, key in metrics:
    a_vals = [x[key] for x in u3]
    b_vals = [x[key] for x in u7]
    d_vals = [b - a for a, b in zip(a_vals, b_vals)]
    a_mean, a_med = statistics.mean(a_vals), statistics.median(a_vals)
    b_mean, b_med = statistics.mean(b_vals), statistics.median(b_vals)
    out.append(
        f"{name:<28} {a_mean:>9.2f} {a_med:>9.2f} {b_mean:>9.2f} {b_med:>9.2f} "
        f"{b_mean-a_mean:>+10.2f} {b_med-a_med:>+10.2f} "
        f"{d_vals[0]:>+9.2f} {d_vals[1]:>+9.2f} {d_vals[2]:>+9.2f} "
        f"{statistics.mean(d_vals):>+12.2f} {statistics.median(d_vals):>+11.2f}")

out.append("")
out.append("Percent deltas (mean of contender means; median-based):")
for name, key in metrics:
    a_vals = [x[key] for x in u3]
    b_vals = [x[key] for x in u7]
    a_mean, b_mean = statistics.mean(a_vals), statistics.mean(b_vals)
    a_med, b_med = statistics.median(a_vals), statistics.median(b_vals)
    out.append(f"- {name:<28} mean {b_mean-a_mean:+.2f} ({(b_mean-a_mean)/a_mean*100:+.1f}%)   median {b_med-a_med:+.2f} ({(b_med-a_med)/a_med*100:+.1f}%)")

out.append("")
out.append("Steps/acceptance aggregates (sum across all 3 runs, steps / accepted / drafts):")
out.append(f"{'Contender':<10} {'chat':>24} {'code':>24} {'prefillDec':>24}")
out.append("-" * 86)
for name, group in (("u3-fixed", u3), ("u7-adapt", u7)):
    c = tuple(sum(x["chat_sa"][i] for x in group) for i in range(3))
    co = tuple(sum(x["code_sa"][i] for x in group) for i in range(3))
    p = tuple(sum(x["prefill_sa"][i] for x in group) for i in range(3))
    out.append(f"{name:<10} {fmt_sa(c):>24} {fmt_sa(co):>24} {fmt_sa(p):>24}")

out.append("")
out.append("Host-noise diagnostics (per test: server decode tok/s, steps, accepted/step, ms per engine step):")
head = (f"{'Run':<12} {'chat#1 dec':>10} {'st':>4} {'ms/st':>6} | {'chat#2 dec':>10} {'st':>4} {'ms/st':>6} | "
        f"{'code#1 dec':>10} {'st':>4} {'ms/st':>6} | {'code#2 dec':>10} {'st':>4} {'ms/st':>6} | "
        f"{'pref#1 dec':>10} {'st':>4} {'ms/st':>6}")
out.append(head)
out.append("-" * len(head))
for l in LABELS:
    res = json.load(open(f"{DIR}/{l}-results.json"))
    tests = {(t["name"], t["rep"]): t for t in res["tests"]}
    cells = []
    for name, rep in (("chat", 1), ("chat", 2), ("code", 1), ("code", 2), ("prefill", 1)):
        t = tests[(name, rep)]
        md = t["metrics_delta"]
        st = int(round(md.get("radiance:engine_steps_total", 0)))
        dec = t["server_timings"]["predicted_per_second"]
        mspst = t["client_total_ms"] / st if st else float("nan")
        cells.append(f"{dec:10.2f} {st:4d} {mspst:6.1f}")
    out.append(f"{l:<12} " + " | ".join(cells))
out.append("- Fixed u3 step/acceptance is deterministic across its 3 runs (chat#1 131-132 st 124-126 acc/390-393 drafts;")
out.append("  chat#2 131 st 124/390; code 165-166 st 346-349 acc/492-495 drafts; prefill 66-67 st 186-189 acc/195-198 drafts).")
out.append("  Its per-step latency still swings ~3x on identical step counts (code#1 22.0/24.6/62.1 ms/st in r1/r2/r3;")
out.append("  chat#2 60.4/21.2/21.5 ms/st), so collapsed decode tok/s there is host contention, not the contender.")
out.append("- u7-adapt-r2 is the most host-contaminated run (code#2 140.7 ms/st, chat#1 56.2 ms/st): its 27-86 tok/s decodes are not")
out.append("  contender effects (its steps/acceptance are the best of the u7 runs: chat#2 99 st 155 acc, code 135-140 st 369-376 acc).")
out.append("- Algorithmic (host-independent) signals: u7-adapt chat#1 consistently 115-116 st vs u3 131-132 (acc/st 1.22-1.25 vs 0.95);")
out.append("  code is 166 st on u7 r1/r3 (same 2.10 acc/st as fixed) but 135-140 st at 2.64-2.79 acc/st on r2; prefillDec 67/36/66 st vs 67/67/66.")

out.append("")
out.append("Notes:")
out.append("- res% = (pinned + slab)/total routed experts from each server log (routed = 10240); held is the VRAM already")
out.append("  held by the desktop/driver before the model, as reported at startup.")
out.append("- chat mean = mean(chat#1, chat#2); code mean = mean(code#1, code#2); prefillDec = prefill#1 decode tok/s;")
out.append("  decodeMean = mean of all 5 tests (server predicted_per_second); TTFTmean = mean of the 5 server ttft_ms.")
out.append("- All 6 runs emitted the single W device memlock warning and 0 errors; all report 'io_uring available'.")
out.append("- Draft-window startup telemetry:")
out.append("    u3-fixed: no --draft-window override; default fixed, depth 3, block of 4 rows.")
out.append("    u7-adapt: '--draft-window adaptive with a block drafter: the block of 7 is proposed whole, and each")
out.append("             sequence verifies the first min(D, its stop) of it'; 'draft depth: adaptive, 1..7'.")
out.append("- Host is a shared desktop and load rose across the session (see loadavg column and per-run host MemAvailable);")
out.append("  the interleave plus alternating start order on pair 2 is the guard against drift.")

open(f"{DIR}/SUMMARY.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
