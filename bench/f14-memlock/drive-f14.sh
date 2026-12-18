#!/bin/bash
# F14 driver: boots sequentially, one container at a time, watchdog armed by
# run-f14.sh before the first request of each boot. No app on the desktop is
# touched: the desktop's VRAM is measured and reported, never freed.
#
#   ./drive-f14.sh [boots] [reps] [image]
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOOTS="${1:-3}"
REPS="${2:-3}"
IMAGE="${3:-localhost/radiance:gfx1030-f11-p2}"
COOLDOWN="${COOLDOWN:-30}"
LOG="$HERE/f14-driver.log"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }

rm -f "$HERE/WATCHDOG_ABORT"
say "F14 starts: $BOOTS boot(s) x $REPS reps, image $IMAGE"
say "image id: $(podman image inspect --format '{{.Id}}' "$IMAGE")  revision: $(podman image inspect --format '{{index .Labels "org.opencontainers.image.revision"}}' "$IMAGE")"
say "host RAM free: $(free -g | awk '/^Mem:/{print $7}') GiB | swap: $(swapon --show=NAME,SIZE,USED --noheadings) | kernel $(uname -r)"

for i in $(seq 1 "$BOOTS"); do
  say "--- boot $i/$BOOTS ---"
  "$HERE/run-f14.sh" "b${i}" "$IMAGE" "$REPS"
  rc=$?
  if [ -f "$HERE/WATCHDOG_ABORT" ]; then say "ABORT: watchdog fired in boot $i"; exit 99; fi
  if [ "$rc" -ne 0 ]; then say "ABORT: boot $i failed rc=$rc"; exit "$rc"; fi
  if [ "$i" -lt "$BOOTS" ]; then
    say "--- cooldown ${COOLDOWN}s ---"
    sleep "$COOLDOWN"
  fi
done
say "F14 COMPLETE: $BOOTS/$BOOTS boots"
