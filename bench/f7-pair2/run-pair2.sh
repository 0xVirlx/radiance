#!/bin/bash
# pair2: base-r1 vs main @61343d2a, secuencial, con watchdog de GPU.
# No toca la sesión de escritorio: si amdgpu hace reset/timeout, mata el contenedor.
set -uo pipefail
DIR="/tmp/radiance-bench/f7-pair2"
LOG="$DIR/pair2-driver.log"
ARM="$DIR/run-arm.sh"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }

vram_gib() { awk -v v="$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1)" 'BEGIN{printf "%.2f", v/1073741824}'; }

# watchdog: aborta si el kernel registra fallo de GPU
watchdog() {
  local name="$1"
  while podman container exists "$name" 2>/dev/null; do
    if journalctl -k --since "-2min" 2>/dev/null | grep -qiE "amdgpu.*(ring .*timeout|GPU reset|VM_L2|IH ring.*timeout)"; then
      say "WATCHDOG: fallo de GPU en el kernel; mato $name"
      podman kill "$name" >/dev/null 2>&1 || true
      return 1
    fi
    sleep 10
  done
}

run_arm() {
  local label="$1" image="$2" name="radiance-f7-${1}"
  say "=== $label empieza (VRAM escritorio: $(vram_gib) GiB) ==="
  watchdog "$name" &
  local wd=$!
  "$ARM" "$label" "$image" >> "$LOG" 2>&1
  local rc=$?
  kill "$wd" 2>/dev/null || true
  say "=== $label termina rc=$rc (VRAM escritorio: $(vram_gib) GiB) ==="
  return $rc
}

say "pair2 arranca. Imágenes: base-r1=$(podman image exists localhost/radiance:gfx1030-base-r1 && echo ok) main=$(podman image exists localhost/radiance:gfx1030 && echo ok)"
say "RAM libre: $(free -g | awk '/^Mem:/{print $7}') GiB · VRAM escritorio: $(vram_gib) GiB"

run_arm "base-r1" "localhost/radiance:gfx1030-base-r1"
say "--- pausa de 60s entre brazos para que enfríe ---"
sleep 60
run_arm "main" "localhost/radiance:gfx1030"

say "=== RESUMEN ==="
for f in "$DIR"/base-r1-results.json "$DIR"/main-results.json; do
  [ -f "$f" ] && say "$(basename "$f"): $(head -c 400 "$f")" || say "FALTA $(basename "$f")"
done
say "pair2 fin"
