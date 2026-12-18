#!/bin/bash
# F16: how the boot fill's free-slot floor was chosen. One boot per value of
# RADIANCE_F16_FLOOR (MoverConfig::fill_floor) on the sweep image, one container at a time, 30 s of
# cooldown; then the boot fill and the first request of each boot, from its results JSON.
#
# The sweep image is built from the branch `f16-floor-sweep`, which is the phase's engine commit
# with one added line: engine_load reads the floor from RADIANCE_F16_FLOOR instead of computing
# `2 * RAD_PLACE_MOVES_PER_STEP`. Not for merge -- it exists so the value the phase bakes in is
# chosen from 12 boots that differ in nothing else.
#
# The floor is a number of slots of the routed experts' class (1.52 MiB each on Qwen4-35B-A3B at
# 16 GB): it is a floor on the free slots the fill leaves, so 0 is F15's fill, 96 is the nearest
# value that keeps the boot fill at 600 MiB, and 128 is two dispatches at the full move budget,
# which is what the phase ships.
#
#   ./sweep-floor.sh <sweep-image> [<v>...]        (default values: 0 32 64 96 128)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${1:?sweep image}"
shift
VALUES=("$@")
[ ${#VALUES[@]} -eq 0 ] && VALUES=(0 32 64 96 128)
COOLDOWN=30
TAG="sweep"

rm -f "$HERE/WATCHDOG_ABORT"
for v in "${VALUES[@]}"; do
  RUN="${TAG}-f${v}"
  echo "[$(date -u +%H:%M:%SZ)] floor $v -> $RUN" | tee -a "$HERE/f16-driver.log"
  RAD_EXTRA_ENV="RADIANCE_F16_FLOOR=${v}" "$HERE/run-f16.sh" "$RUN" "$IMAGE" 1 \
    || { echo "floor $v failed" | tee -a "$HERE/f16-driver.log"; exit 1; }
  [ -f "$HERE/WATCHDOG_ABORT" ] && { echo "aborting: watchdog" | tee -a "$HERE/f16-driver.log"; exit 99; }
  sleep "$COOLDOWN"
done

python3 - "$HERE" "${VALUES[@]}" <<'PY'
import json, os, sys
here, values = sys.argv[1], sys.argv[2:]
print("{:>6} {:>9} {:>9} {:>9} {:>9} {:>8} {:>7} {:>10} {:>11}".format(
    "floor", "fill MiB", "fill prom", "1st starv", "1st H2D", "1st prom", "hit %",
    "run starv", "run H2D MiB"))
for v in values:
    p = os.path.join(here, "sweep-f%s-results.json" % v)
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    b = [r for r in d["runs"] if r["scenario"] == "boot"][0]["B"]
    s = b["stats_delta"]
    rd = s["routed"] or 1
    print("{:>6} {:>9.0f} {:>9d} {:>9d} {:>9.0f} {:>8d} {:>7.2f} {:>10d} {:>11.0f}".format(
        int(v), d["stats_at_ready"]["h2d_mib"], d["stats_at_ready"]["promotions"],
        s["starved_slab"], s["h2d_mib"], s["promotions"], 100.0 * s["routed_res"] / rd,
        d["stats_at_end"]["starved_slab"], d["stats_at_end"]["h2d_mib"]))
PY
