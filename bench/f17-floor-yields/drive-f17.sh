#!/bin/bash
# F17 driver: four images interleaved, one container at a time, 30 s of cooldown between arms.
#
#   base   localhost/radiance:gfx1030-f11-p2   F11's shipped build: no seed, the guard (nothing
#                                              fills before the first step)
#   seed   localhost/radiance:gfx1030-f15      F15: the seeded boot fill, no free-slot floor
#   floor  localhost/radiance:gfx1030-f16      F16: the boot fill stops at its floor
#   yield  localhost/radiance:gfx1030-f17      this phase: that floor, spent once the arena recalls
#
# A block is base seed floor yield yield floor seed base, so each arm sits at every position of its
# block and the arm contrast is not the order contrast.  A boot is an arm (the boot fill happens
# once per process), so the arm count is the boot count: 2 blocks x 8 = 16 boots, 4 per image.  Two
# cells per boot come from the one1 sequences, which repeat inside a boot; the boot cell cannot,
# and its repetition is the boot count.
#
#   ./drive-f17.sh <base-image> <seed-image> <floor-image> <yield-image> [blocks] [cooldown_s]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${1:?base image}"
SEED="${2:?seed image}"
FLOOR="${3:?floor image}"
YIELD="${4:?yield image}"
BLOCKS="${5:-2}"
COOLDOWN="${6:-30}"

rm -f "$HERE/WATCHDOG_ABORT"
for b in $(seq 1 "$BLOCKS"); do
  for cell in "base a" "seed a" "floor a" "yield a" "yield b" "floor b" "seed b" "base b"; do
    set -- $cell
    arm="$1"; tag="$2"
    case "$arm" in
      base)  IMG="$BASE" ;;
      seed)  IMG="$SEED" ;;
      floor) IMG="$FLOOR" ;;
      yield) IMG="$YIELD" ;;
    esac
    RUN="$arm-b$b$tag"
    echo "[$(date -u +%H:%M:%SZ)] arm $RUN (image $IMG)" | tee -a "$HERE/f17-driver.log"
    "$HERE/run-f17.sh" "$RUN" "$IMG" 1 || { echo "arm $RUN failed" | tee -a "$HERE/f17-driver.log"; exit 1; }
    [ -f "$HERE/WATCHDOG_ABORT" ] && { echo "aborting: watchdog" | tee -a "$HERE/f17-driver.log"; exit 99; }
    sleep "$COOLDOWN"
  done
done
echo "[$(date -u +%H:%M:%SZ)] suite done" | tee -a "$HERE/f17-driver.log"
