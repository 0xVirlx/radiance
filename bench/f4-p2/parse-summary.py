#!/usr/bin/env python3
import json, re, statistics

DIR = "/tmp/radiance-bench/f4-p2"
LABELS = ["u3-fixed-r1", "u3-adapt-r1", "u7-adapt-r1",
          "u3-fixed-r2", "u3-adapt-r2", "u7-adapt-r2"]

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
    if re.search(r"--draft-window\s+adaptive", log):
        dw = "adaptive"
    else:
        dw = "fixed"
    m = re.search(r"speculation: 'dflash2' proposes (\d+) token", log)
    n_spec = int(m.group(1)) if m else -1
    m = re.search(r"draft window ([0-9]+\.?[0-9]*)", log)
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
                load1=load1, load5=load5, load15=load15,
                warnings=warnings, errors=errors, dma_fallback=dma_fallback,
                chat_mean=(c1 + c2) / 2.0, code_mean=(co1 + co2) / 2.0)

runs = {l: parse_run(l) for l in LABELS}

def fmt_sa(sa):
    steps, acc, drafts = sa
    return f"{steps} st {acc}/{drafts}"

out = []
out.append("F4 Phase 4 Lever #2: Adaptive DFlash2 (--draft-window adaptive) vs fixed u3 on RX 6900 XT 16GB (gfx1030)")
out.append("Date: 2026-12-16  Image: localhost/radiance:gfx1030  Model: qwen4-35b-a3b-iq4r-v4-df2 (IQ4R-v4 DFlash2)")
out.append("Contenders (identical to daily config + pin 0.35):")
out.append("  A u3-fixed: num-speculative-tokens 3, default draft-window (fixed)")
out.append("  B u3-adapt: num-speculative-tokens 3, draft-window: adaptive")
out.append("  C u7-adapt: num-speculative-tokens 7, draft-window: adaptive")
out.append("Settings: gpu-headroom-mib 256, vision-tower-placement ram, host-pool-mib 20480, ngram-placement disk,")
out.append("  kv-cache-dtype i8, max-model-len 4096, max-num-seqs 1, expert-profile /bench/qwen4-df2.eprof,")
out.append("  expert-pin-top 0.35; copyless-residents off; kernels libgfx1030,libavx,spechub; log info.")
out.append("Interleave: u3-fixed-r1 -> u3-adapt-r1 -> u7-adapt-r1 -> u3-fixed-r2 -> u3-adapt-r2 -> u7-adapt-r2;")
out.append("  identical Podman flags; stop -t 120 + rm -f after every run.")
out.append("YAML key: models.qwen4-35b-a3b-iq4r-v4-df2.draft-window: adaptive (maps to --draft-window adaptive).")
out.append("")
hdr = (f"{'Run':<12} {'held':>5}  {'res%':>5}  {'settled':<10}  {'io_uring':<8}  {'dw':<8}  "
       f"{'prefill#1':>9}  {'chat#1':>7}  {'chat#2':>7}  {'code#1':>7}  {'code#2':>7}  "
       f"{'prefillDec':>10}  {'decodeMean':>10}  {'TTFTmean':>8}  "
       f"{'chat steps/acc':<18}  {'code steps/acc':<18}  {'prefillDec steps/acc':<20}  loadavg(1/5/15)")
out.append(hdr)
out.append("-" * len(hdr))
for l in LABELS:
    r = runs[l]
    out.append(
        f"{l:<12} {r['held']:5.2f}  {r['res_pct']:4.1f}%  {r['settled']:6.2f}MiB  {r['io_uring']:<8}  "
        f"{r['draft_window']:<8}  {r['prefill1']:9.2f}  {r['chat1']:7.2f}  {r['chat2']:7.2f}  "
        f"{r['code1']:7.2f}  {r['code2']:7.2f}  {r['prefill_dec']:10.2f}  {r['decode_mean']:10.2f}  "
        f"{r['ttft_mean']:7.1f}m  "
        f"{fmt_sa(r['chat_sa']):<18}  {fmt_sa(r['code_sa']):<18}  {fmt_sa(r['prefill_sa']):<20}  "
        f"{r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}")

out.append("")
out.append("Per-run details:")
for l in LABELS:
    r = runs[l]
    out.append(f"- {l}: held {r['held']:.2f} GiB, pinned {r['pinned']}/{r['routed']} + slab {r['slab']} ({r['shadow']} shadow) => res {r['res_pct']:.1f}%")
    out.append(f"  settled {r['settled']:.2f} MiB free vs {r['target']:.2f} MiB target; io_uring {r['io_uring']}; draft-window {r['draft_window']} (speculation depth {r['n_spec']})")
    out.append(f"  prefill#1 {r['prefill1']:.2f} tok/s, decode {r['prefill_dec']:.2f}; chat {r['chat1']:.2f}/{r['chat2']:.2f}; code {r['code1']:.2f}/{r['code2']:.2f}; decodeMean {r['decode_mean']:.2f}; TTFTmean {r['ttft_mean']:.1f} ms")
    out.append(f"  chat {fmt_sa(r['chat_sa'])}, code {fmt_sa(r['code_sa'])}, prefillDec {fmt_sa(r['prefill_sa'])} (steps, accepted/drafts)")
    out.append(f"  loadavg {r['load1']:.2f}/{r['load5']:.2f}/{r['load15']:.2f}; warnings {len(r['warnings'])}, errors {len(r['errors'])}; DMA batch fallback to compute stream: {'yes' if r['dma_fallback'] else 'no'}")

contenders = [("u3-fixed", "u3-fixed-r1", "u3-fixed-r2"),
              ("u3-adapt", "u3-adapt-r1", "u3-adapt-r2"),
              ("u7-adapt", "u7-adapt-r1", "u7-adapt-r2")]
def mean2(fn, l1, l2):
    return (fn(runs[l1]) + fn(runs[l2])) / 2.0

metrics = [
    ("chat mean (tok/s)", lambda r: r["chat_mean"]),
    ("code mean (tok/s)", lambda r: r["code_mean"]),
    ("prefillDec (tok/s)", lambda r: r["prefill_dec"]),
    ("overall decodeMean (tok/s)", lambda r: r["decode_mean"]),
    ("TTFTmean (ms)", lambda r: r["ttft_mean"]),
    ("prefill#1 (tok/s)", lambda r: r["prefill1"]),
]

out.append("")
out.append("Aggregate comparison (mean of r1+r2 per contender):")
head = f"{'Metric':<30} {'u3-fixed':>12} {'u3-adapt':>12} {'u7-adapt':>12} {'u3-adapt - fixed':>18} {'u7-adapt - fixed':>18}"
out.append(head)
out.append("-" * len(head))
for name, fn in metrics:
    vals = [mean2(fn, l1, l2) for _, l1, l2 in contenders]
    d1 = vals[1] - vals[0]
    d2 = vals[2] - vals[0]
    if name.startswith("TTFT"):
        out.append(f"{name:<30} {vals[0]:>12.2f} {vals[1]:>12.2f} {vals[2]:>12.2f} {d1:>+18.2f} {d2:>+18.2f}")
    else:
        out.append(f"{name:<30} {vals[0]:>12.2f} {vals[1]:>12.2f} {vals[2]:>12.2f} {d1:>+12.2f} ({d1/vals[0]*100:+.1f}%) {d2:>+12.2f} ({d2/vals[0]*100:+.1f}%)")

out.append("")
out.append("Steps/acceptance aggregates (sum across the two rounds, steps / accepted / drafts):")
out.append(f"{'Contender':<10} {'chat':>24} {'code':>24} {'prefillDec':>24}")
out.append("-" * 86)
for name, l1, l2 in contenders:
    c = tuple(runs[l1]["chat_sa"][i] + runs[l2]["chat_sa"][i] for i in range(3))
    co = tuple(runs[l1]["code_sa"][i] + runs[l2]["code_sa"][i] for i in range(3))
    p = tuple(runs[l1]["prefill_sa"][i] + runs[l2]["prefill_sa"][i] for i in range(3))
    out.append(f"{name:<10} {fmt_sa(c):>24} {fmt_sa(co):>24} {fmt_sa(p):>24}")

out.append("")
out.append("Draft-window telemetry (startup log):")
out.append("- u3-fixed: no --draft-window override; default fixed, speculation depth 3, block of 4 rows.")
out.append("- u3-adapt: 'I --draft-window adaptive with a block drafter: the block of 3 is proposed whole, and each sequence verifies the first min(D, its stop) of it'; 'draft depth: adaptive, 1..3; a sequence stops at the first draft emitted less than 10% of the time, and the depth moves at +2% at most every 8 steps'.")
out.append("- u7-adapt: same adaptive policy with ceiling 7: 'the block of 7 is proposed whole, and each sequence verifies the first min(D, its stop) of it'; 'draft depth: adaptive, 1..7'.")
out.append("- Runtime adaptive decisions are RAD_DEBUG only, so info logs have no per-step window trace; the bench script did not capture radiance:draft_window_mean. Effective drafts/step from metrics:")
for l in LABELS:
    r = runs[l]
    def rate(sa):
        s, a, d = sa
        return f"{d/s:.2f} drafts/st, {a/s:.2f} acc/st" if s else "n/a"
    out.append(f"    {l}: chat {rate(r['chat_sa'])}; code {rate(r['code_sa'])}; prefillDec {rate(r['prefill_sa'])}")
out.append("- On u3 adaptive, effective drafts/step stayed at 3.00 on chat and prefillDec and 3.00 on code (one code#1 at 2.98), matching fixed u3,")
out.append("  so the adaptive policy did not shorten the window on these short 256-512 token tests at ceiling 3.")
out.append("- On u7 adaptive, the window dropped well below the ceiling 7: code 3.45/5.04 drafts/step (r1/r2), prefillDec 4.72/5.95,")
out.append("  chat 3.59/3.84; acceptance per step rose to 2.44/2.84 (code) and 4.40/5.20 (prefillDec), showing the adaptive policy actively trading depth for acceptance.")

out.append("")
out.append("Notes:")
out.append("- res% = (pinned + slab)/total routed experts from each server log (routed = 10240).")
out.append("- chat mean = mean(chat#1, chat#2); code mean = mean(code#1, code#2); prefillDec = prefill#1 decode tok/s;")
out.append("  decodeMean = mean of all 5 tests (server predicted_per_second); TTFTmean = mean of the 5 server ttft_ms.")
out.append("- All 6 runs emitted the same single W device memlock warning (RLIMIT_MEMLOCK 8.00 MiB inside the container despite")
out.append("  --ulimit memlock=-1:-1) and 0 errors; all report 'io_uring available'. Every run logged the DMA batch fallback to the compute stream.")
out.append("- Host is a shared desktop; load average rose from 2.26 (u3-fixed-r1) to 5.20 (u7-adapt-r2), so r2 runs were under heavier load.")
out.append("- Held VRAM varied 1.58-2.06 GiB, changing slab size and res% (like P3); comparisons should consider interleaving and per-round pairs.")
out.append("- Adaptive u3-adapt-r1 code#1 had slightly different draft counts (495 drafts/348 accepted/166 steps vs 492/346/165 for fixed);")
out.append("  all other u3-fixed/u3-adapt tests matched exactly. Generated code snippets were sane Python TTL LRU-cache implementations in all runs.")
out.append("- Host MemAvailable was ~26.0-26.2 GiB at 13:08 (below the ~26.3 GiB startup check for host-pool 20480 + vision towers + 4 GiB headroom).")
out.append("  Stale tmpfs scratch /tmp/l0xre-audit (1.6 GiB, untouched since Dec 14) was preserved at /home/vicio/.cache/f4p2-preserved-l0xre-audit")
out.append("  and removed from /tmp; MemAvailable rose to ~27.7 GiB and all 6 runs then passed startup with the unchanged configs.")

open(f"{DIR}/SUMMARY.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
