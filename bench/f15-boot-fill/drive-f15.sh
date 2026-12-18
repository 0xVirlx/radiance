#!/bin/bash
# F15 driver: three images interleaved, one container at a time, 30 s of cooldown between arms.
#
#   base   localhost/radiance:gfx1030-f11-p2   the guard, no seed (F11's image)
#   seed   localhost/radiance:gfx1030-f15      the seed and the guard relaxed (the change)
#   guard  localhost/radiance:gfx1030-f15g     the guard dropped, the ranking cold (not for merge)
#
# A block is base seed guard guard seed base, so each arm sits at every position of its block and
# the arm contrast is not the order contrast.  A boot is an arm (the boot fill happens once per
# process), so the arm count is the boot count: 2 blocks x 6 = 12 boots, 4 per image.  Two cells
# per boot come from the one1 sequences, which repeat inside a boot; the boot cell cannot, and its
# repetition is the boot count.
#
#   ./drive-f15.sh <base-image> <seed-image> <guard-image> [blocks] [cooldown_s]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${1:?base image}"
SEED="${2:?seed image}"
GUARD="${3:?guard image}"
BLOCKS="${4:-2}"
COOLDOWN="${5:-30}"

rm -f "$HERE/WATCHDOG_ABORT"
for b in $(seq 1 "$BLOCKS"); do
  for cell in "base a" "seed a" "guard a" "guard b" "seed b" "base b"; do
    set -- $cell
    arm="$1"; tag="$2"
    case "$arm" in
      base)  IMG="$BASE" ;;
      seed)  IMG="$SEED" ;;
      guard) IMG="$GUARD" ;;
    esac
    RUN="$arm-b$b$tag"
    echo "[$(date -u +%H:%M:%SZ)] arm $RUN (image $IMG)" | tee -a "$HERE/f15-driver.log"
    "$HERE/run-f15.sh" "$RUN" "$IMG" 1 || { echo "arm $RUN failed" | tee -a "$HERE/f15-driver.log"; exit 1; }
    [ -f "$HERE/WATCHDOG_ABORT" ] && { echo "aborting: watchdog" | tee -a "$HERE/f15-driver.log"; exit 99; }
    sleep "$COOLDOWN"
  done
done
echo "[$(date -u +%H:%M:%SZ)] suite done" | tee -a "$HERE/f15-driver.log"
