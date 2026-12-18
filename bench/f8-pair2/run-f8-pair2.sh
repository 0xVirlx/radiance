#!/bin/bash
# F8 pair2: 6 balanced AB/BA pairs (12 sequential arms), base-r1 vs main @61343d2a.
# Active GPU watchdog kills container and aborts suite on ring timeout / GPU reset / VM fault.
set -uo pipefail

DIR="/tmp/radiance-bench/f8-pair2"
LOG="$DIR/f8-driver.log"
ARM="$DIR/run-arm.sh"
IMG_BASE="localhost/radiance:gfx1030-base-r1"
IMG_MAIN="localhost/radiance:gfx1030"
COOLDOWN=30

rm -f "$DIR/WATCHDOG_ABORT"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }

vram_gib() {
  awk -v v="$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)" \
    'BEGIN{printf "%.2f", v/1073741824}'
}

junction_c() {
  for p in /sys/class/drm/card*/device/hwmon/hwmon*/temp*_label; do
    if [ -f "$p" ] && [ "$(cat "$p")" = "junction" ]; then
      awk -v v="$(cat "${p%_label}_input")" 'BEGIN{printf "%.1f", v/1000}'
      return 0
    fi
  done
  echo "NA"
}

# Watchdog: runs continuously until stopped by parent; polls kernel journal every 3s and tracks peak junction temp.
watchdog() {
  local name="$1" run_id="$2" since_ts="$3"
  local peak_file="$DIR/${run_id}-peak-temp.txt"
  local max_mc=0
  local jpath=""
  for p in /sys/class/drm/card*/device/hwmon/hwmon*/temp*_label; do
    if [ -f "$p" ] && [ "$(cat "$p")" = "junction" ]; then
      jpath="${p%_label}_input"
      break
    fi
  done

  while true; do
    if [ -n "$jpath" ] && [ -f "$jpath" ]; then
      local cur_mc
      cur_mc="$(cat "$jpath" 2>/dev/null || echo 0)"
      if [ "$cur_mc" -gt "$max_mc" ]; then
        max_mc="$cur_mc"
        awk -v v="$max_mc" 'BEGIN{printf "%.1f\n", v/1000}' > "$peak_file"
      fi
    fi
    if journalctl -k --since "$since_ts" 2>/dev/null | grep -qiE "amdgpu.*(ring .*timeout|GPU reset|VM_L2|IH ring.*timeout|page fault)|kfd.*(fault|reset)"; then
      say "WATCHDOG: fallo de GPU detectado en kernel; mato $name y aborto suite"
      touch "$DIR/WATCHDOG_ABORT"
      podman kill "$name" >/dev/null 2>&1 || true
      return 1
    fi
    sleep 3
  done
}

run_arm() {
  local run_id="$1" image="$2" name="radiance-f8-${1}"
  local since_ts
  since_ts="$(date '+%Y-%m-%d %H:%M:%S')"
  say "=== $run_id empieza (VRAM=$(vram_gib) GiB, junc=$(junction_c)C) ==="
  watchdog "$name" "$run_id" "$since_ts" &
  local wd=$!
  "$ARM" "$run_id" "$image" >> "$LOG" 2>&1
  local rc=$?
  kill "$wd" 2>/dev/null || true
  wait "$wd" 2>/dev/null || true
  local peak="NA"
  [ -f "$DIR/${run_id}-peak-temp.txt" ] && peak="$(cat "$DIR/${run_id}-peak-temp.txt")"
  say "=== $run_id termina rc=$rc (VRAM=$(vram_gib) GiB, junc=$(junction_c)C, peak_junc=${peak}C) ==="
  if [ -f "$DIR/WATCHDOG_ABORT" ]; then
    say "ABORT: watchdog triggered during $run_id"
    exit 99
  fi
  if [ "$rc" -ne 0 ]; then
    say "ABORT: $run_id failed with rc=$rc"
    exit "$rc"
  fi
}

say "F8 pair2 arranca (6 pares AB/BA = 12 brazos). Imágenes: base-r1=$(podman image exists "$IMG_BASE" && echo ok) main=$(podman image exists "$IMG_MAIN" && echo ok)"
say "RAM libre: $(free -g | awk '/^Mem:/{print $7}') GiB · VRAM escritorio: $(vram_gib) GiB · junc: $(junction_c)C"

# Balanced sequence: AB, BA, BA, AB, AB, BA
# base-r1 positions: 1,4,6,7,9,12 (mean 6.50); main positions: 2,3,5,8,10,11 (mean 6.50)
SCHEDULE=(
  "p1-base-r1:$IMG_BASE"
  "p1-main:$IMG_MAIN"
  "p2-main:$IMG_MAIN"
  "p2-base-r1:$IMG_BASE"
  "p3-main:$IMG_MAIN"
  "p3-base-r1:$IMG_BASE"
  "p4-base-r1:$IMG_BASE"
  "p4-main:$IMG_MAIN"
  "p5-base-r1:$IMG_BASE"
  "p5-main:$IMG_MAIN"
  "p6-main:$IMG_MAIN"
  "p6-base-r1:$IMG_BASE"
)

total=${#SCHEDULE[@]}
idx=0
for item in "${SCHEDULE[@]}"; do
  idx=$((idx + 1))
  run_id="${item%%:*}"
  image="${item#*:}"
  say "--- [$idx/$total] $run_id ---"
  run_arm "$run_id" "$image"
  if [ "$idx" -lt "$total" ]; then
    say "--- pausa ${COOLDOWN}s (VRAM=$(vram_gib) GiB, junc=$(junction_c)C) ---"
    sleep "$COOLDOWN"
  fi
done

say "F8 pair2 COMPLETE: $total/$total arms succeeded"
