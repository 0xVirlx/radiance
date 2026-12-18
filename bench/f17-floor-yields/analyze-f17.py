#!/usr/bin/env python3
"""F17: the boot fill's floor, spent on the arena's recall, from the run JSONs here.

Reads every run the driver made (``<arm>-b<block><a|b>-results.json``), never the ``smoke-*``
runs, and prints one row per arm and cell: medians and the min-max, plus the per-boot rows the
tables are re-counted from.  A boot is an arm, so the boot cell has as many samples as there are
boots of that arm; the one1 cells repeat twice per boot.

The ``yield`` arm's lever fires at most once a boot and leaves a line in the server log (``the boot
fill's floor yields``); the count of boots whose log carries it is printed with the arm, so the
record can say whether the boots measured are boots where the recall happened.

  python3 analyze-f17.py            the table
  python3 analyze-f17.py --per-boot one row per boot, cell by cell
  python3 analyze-f17.py --json     the same as JSON, for the SUMMARY
"""
import glob
import gzip
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ("base", "seed", "floor", "yield")
CELLS = ("boot", "one1", "one1#2")


def req_row(r):
    d = r["stats_delta"]
    st = r["server_timings"] or {}
    return {
        "ttft_ms": r["ttft_ms"],
        "srv_ttft_ms": st.get("ttft_ms"),
        "srv_prompt_ms": st.get("prompt_ms"),
        "dec1_ms": r["first_dec_step_ms"],
        "total_ms": r["total_ms"],
        "h2d_mib": d["h2d_mib"],
        "stream_mib": d["stream_mib"],
        "staged_mib": d["staged_mib"],
        "promotions": d["promotions"],
        "demotions": d["demotions"],
        "dispatches": d["dispatches"],
        "starved_slab": d["starved_slab"],
        "routed": d["routed"],
        "routed_res": d["routed_res"],
    }


def open_json(path):
    """The run JSONs are gzipped when the phase closes (docs/BENCH.md), plain while it runs."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def server_log(run):
    """The run's server log, plain while the phase runs and gzipped once it closes."""
    for path in (os.path.join(HERE, run + "-server.log"),
                 os.path.join(HERE, run + "-server.log.gz")):
        if os.path.exists(path):
            with open_json(path) as f:
                return f.read()
    return ""


def load():
    runs = []
    # One run per name: the plain JSON while the phase runs, the gzipped one it closes with. Both
    # can sit here after a replay that gunzipped a run to read it, and counting it twice would
    # double it in every median.
    by_name = {}
    for p in sorted(glob.glob(os.path.join(HERE, "*-results.json"))):
        by_name.setdefault(os.path.basename(p)[: -len("-results.json")], p)
    for p in sorted(glob.glob(os.path.join(HERE, "*-results.json.gz"))):
        by_name.setdefault(os.path.basename(p)[: -len("-results.json.gz")], p)
    for name, p in sorted(by_name.items()):
        if name.startswith("smoke-") or not name.startswith(("base-", "seed-", "floor-", "yield-")):
            continue    # the floor sweep's boots are read by sweep-floor.sh, not by this table
        arm, block = name.split("-b")
        with open_json(p) as f:
            d = json.load(f)
        runs.append({"run": name, "arm": arm, "block": block, "doc": d,
                     "log": server_log(name)})
    return runs


def stat(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return {
        "n": len(vals),
        "med": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def main():
    runs = load()
    if not runs:
        raise SystemExit("no run JSONs in %s" % HERE)
    out = {"runs": [r["run"] for r in runs], "arms": {}}

    for arm in ARMS:
        rs = [r for r in runs if r["arm"] == arm]
        if not rs:
            continue
        a = {"boots": len(rs)}
        # The lever's own evidence: the recall line Mover::reclaim logs once a boot. A boot of the
        # yield arm without it measured a run where the floor was never spent, and its cells are
        # F16's.
        a["yield_line_boots"] = sum(1 for r in rs if "the boot fill's floor yields" in r["log"])

        # The boot window itself: what the process copied after `start()` and before the first
        # request. The fill lands between start() and /health being served, so it is already in the
        # first /stats reading (dispatches still 0), and the 3 s sample below it is the rest of the
        # window, which is empty by construction.
        a["boot_fill"] = {
            "h2d_mib": stat([r["doc"]["stats_at_ready"]["h2d_mib"] for r in rs]),
            "promotions": stat([r["doc"]["stats_at_ready"]["promotions"] for r in rs]),
            "starved_slab": stat([r["doc"]["stats_at_ready"]["starved_slab"] for r in rs]),
            "dispatches_at_ready": stat([r["doc"]["stats_at_ready"]["dispatches"] for r in rs]),
            "flex_at_ready_of_cap_mib": stat(
                [r["doc"]["stats_at_ready"]["flex_mib"] for r in rs]),
            "flex_cap_at_ready_mib": stat(
                [r["doc"]["stats_at_ready"]["flex_cap_mib"] for r in rs]),
            "idle_window_h2d_mib": stat([
                r["doc"]["runs"][0]["idle"][-1]["h2d_mib"] - r["doc"]["runs"][0]["idle"][0]["h2d_mib"]
                for r in rs]),
        }

        for cell in CELLS:
            keys = [k for k in ("ttft_ms", "srv_ttft_ms", "srv_prompt_ms", "dec1_ms",
                                "total_ms", "h2d_mib", "stream_mib", "staged_mib",
                                "promotions", "demotions", "dispatches", "starved_slab",
                                "routed", "routed_res")]
            for half in ("A", "B"):
                rows = []
                for r in rs:
                    for entry in r["doc"]["runs"]:
                        if entry["scenario"] != cell or half not in entry:
                            continue
                        rows.append(req_row(entry[half]))
                if not rows:
                    continue
                a[cell + "_" + half] = {k: stat([row[k] for row in rows]) for k in keys}
                a[cell + "_" + half]["hit_pct"] = stat([
                    100.0 * row["routed_res"] / row["routed"] for row in rows if row["routed"]])
            if cell.startswith("one1"):
                a[cell + "_idle_h2d_mib"] = stat([
                    entry["idle"][-1]["h2d_mib"] - entry["idle"][0]["h2d_mib"]
                    for r in rs for entry in r["doc"]["runs"] if entry["scenario"] == cell])
                a[cell + "_idle_promotions"] = stat([
                    entry["idle"][-1]["promotions"] - entry["idle"][0]["promotions"]
                    for r in rs for entry in r["doc"]["runs"] if entry["scenario"] == cell])
        a["run_total"] = {k: stat([r["doc"]["run_total"][k] for r in rs])
                          for k in r["doc"]["run_total"]}
        # Whole process: the /stats counters at exit. They start at zero, so the reading is the
        # total; `run_total` above is the same minus everything already copied at /health, i.e. the
        # boot fill excluded, and quoting it as a process total understates the seed arm's cost.
        a["process_total"] = {k: stat([r["doc"]["stats_at_end"][k] for r in rs])
                              for k in ("h2d_mib", "d2h_mib", "staged_mib", "stream_mib",
                                        "promotions", "demotions", "starved_slab", "routed",
                                        "routed_res")}
        out["arms"][arm] = a

    # Per-block arm contrast on the boot cell: the same image at the same position of two blocks.
    out["blocks"] = {}
    for arm in ARMS:
        for key in ("ttft_ms", "h2d_mib", "stream_mib", "starved_slab", "routed_res"):
            vals = []
            for r in [x for x in runs if x["arm"] == arm]:
                b = [e for e in r["doc"]["runs"] if e["scenario"] == "boot"][0]["B"]
                vals.append(req_row(b)[key])
            out["blocks"].setdefault(arm, {})[key] = stat(vals)

    if "--per-boot" in sys.argv:
        print("run          fill MiB  prom  B.starv  A.starv  A#2.starv  idle flex  hit %  yield")
        for r in runs:
            doc = r["doc"]
            boot = [e for e in doc["runs"] if e["scenario"] == "boot"][0]["B"]
            ones = [e for e in doc["runs"] if e["scenario"] == "one1"]
            ones2 = [e for e in doc["runs"] if e["scenario"] == "one1#2"]
            bd = boot["stats_delta"]
            a1 = ones[0]["A"]["stats_delta"] if ones else {}
            a2 = ones2[0]["A"]["stats_delta"] if ones2 else {}
            idle = ones[0]["idle"][-1]["flex_mib"] if ones else 0.0
            print("%-12s %8.1f %5d %8d %8d %10d %9.0f %6.2f  %s" % (
                r["run"], doc["stats_at_ready"]["h2d_mib"],
                doc["stats_at_ready"]["promotions"], bd["starved_slab"],
                a1.get("starved_slab", -1), a2.get("starved_slab", -1), idle,
                100.0 * bd["routed_res"] / (bd["routed"] or 1),
                "yes" if "the boot fill's floor yields" in r["log"] else "no"))
        print()

    if "--json" in sys.argv:
        json.dump(out, sys.stdout, indent=2)
        print()
        return

    print("runs: " + ", ".join(out["runs"]))
    hdr = "{:<6} {:<12} {:>18} {:>22} {:>18} {:>14}"
    print(hdr.format("arm", "cell", "TTFT ms med[min-max]", "H2D MiB med[min-max]",
                     "starved med[min-max]", "promo med"))
    for arm, a in out["arms"].items():
        bf = a["boot_fill"]
        print("{:<6} {:<12} {:>18} {:>22} {:>18} {:>14}".format(
            arm, "boot.fill",
            "disp %.0f" % bf["dispatches_at_ready"]["med"],
            "%.0f [%.0f-%.0f]" % (bf["h2d_mib"]["med"], bf["h2d_mib"]["min"], bf["h2d_mib"]["max"]),
            "%.0f [%.0f-%.0f]" % (bf["starved_slab"]["med"], bf["starved_slab"]["min"],
                                  bf["starved_slab"]["max"]),
            "%.0f" % bf["promotions"]["med"]))
        for cell in CELLS:
            if cell + "_A" in a:
                r = a[cell + "_A"]
                print("{:<6} {:<12} {:>18} {:>22} {:>18} {:>14}".format(
                    arm, cell + ".A",
                    "%.1f [%.1f-%.1f]" % (r["ttft_ms"]["med"], r["ttft_ms"]["min"],
                                          r["ttft_ms"]["max"]),
                    "%.0f [%.0f-%.0f]" % (r["h2d_mib"]["med"], r["h2d_mib"]["min"],
                                          r["h2d_mib"]["max"]),
                    "%.0f [%.0f-%.0f]" % (r["starved_slab"]["med"], r["starved_slab"]["min"],
                                          r["starved_slab"]["max"]),
                    "%.0f hit %.1f%%" % (r["promotions"]["med"], r["hit_pct"]["med"])))
            c = a[cell + "_B"]
            print("{:<6} {:<12} {:>18} {:>22} {:>18} {:>14}".format(
                arm, cell + ".B",
                "%.1f [%.1f-%.1f]" % (c["ttft_ms"]["med"], c["ttft_ms"]["min"], c["ttft_ms"]["max"]),
                "%.0f [%.0f-%.0f]" % (c["h2d_mib"]["med"], c["h2d_mib"]["min"], c["h2d_mib"]["max"]),
                "%.0f [%.0f-%.0f]" % (c["starved_slab"]["med"], c["starved_slab"]["min"],
                                      c["starved_slab"]["max"]),
                "%.0f hit %.1f%%" % (c["promotions"]["med"], c["hit_pct"]["med"])))
            if cell.startswith("one1"):
                print("{:<6} {:<12} {:>18} {:>22} {:>18} {:>14}".format(
                    arm, cell + ".idle", "-",
                    "%.0f" % a[cell + "_idle_h2d_mib"]["med"], "-",
                    "%.0f" % a[cell + "_idle_promotions"]["med"]))
        print()


if __name__ == "__main__":
    main()
