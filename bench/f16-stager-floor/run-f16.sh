#!/bin/bash
# F16: one boot's boot-fill cells (bench-f16.py) against one image.  A boot is an arm: the
# boot fill happens once per process, so it cannot be repeated inside one.
#
# Active GPU watchdog: kills the container and aborts the phase on ring timeout, GPU reset or VM
# fault in the kernel log.  Armed before the first request.  The desktop's VRAM is read before the
# arm and recorded with the arm.
#
#   ./run-f16.sh <run_id> <image> [reps]
#
# RAD_EXTRA_ENV="K=V K=V" adds -e flags to the container, for sweep-floor.sh's tuning runs; the
# bench arms pass none.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DIR="$HERE"
RUN_ID="${1:?run_id}"
IMAGE="${2:?image}"
REPS="${3:-1}"
NAME="radiance-f16-${RUN_ID}"
MODEL_DIR="/home/vicio/models/radiance/qwen4-35b-a3b-iq4r-v4-df2"
MARKER="/bench/f16-stager-floor/config.yaml"
LOG="$DIR/f16-driver.log"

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

watchdog() {
  local name="$1" run_id="$2" since_ts="$3"
  local peak_file="$DIR/${run_id}-peak-temp.txt"
  local max_mc=0 jpath=""
  for p in /sys/class/drm/card*/device/hwmon/hwmon*/temp*_label; do
    if [ -f "$p" ] && [ "$(cat "$p")" = "junction" ]; then jpath="${p%_label}_input"; break; fi
  done
  while true; do
    if [ -n "$jpath" ] && [ -f "$jpath" ]; then
      local cur_mc
      cur_mc="$(cat "$jpath" 2>/dev/null || echo 0)"
      if [ "${cur_mc:-0}" -gt "$max_mc" ] 2>/dev/null; then
        max_mc="$cur_mc"
        awk -v v="$max_mc" 'BEGIN{printf "%.1f\n", v/1000}' > "$peak_file"
      fi
    fi
    if journalctl -k --since "$since_ts" 2>/dev/null \
        | grep -qiE "amdgpu.*(ring .*timeout|GPU reset|VM_L2|IH ring.*timeout|page fault)|kfd.*(fault|reset)"; then
      say "WATCHDOG: GPU failure in the kernel log; killing $name and aborting"
      touch "$DIR/WATCHDOG_ABORT"
      podman kill "$name" >/dev/null 2>&1 || true
      return 1
    fi
    sleep 3
  done
}

cleanup() {
  podman logs "$NAME" > "$DIR/${RUN_ID}-server.log" 2>&1 || true
  podman rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

podman rm -f "$NAME" >/dev/null 2>&1 || true
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
say "=== $RUN_ID starts (image $IMAGE, VRAM=$(vram_gib) GiB, junc=$(junction_c)C, reps=$REPS) ==="
say "host: $(git -C "$ROOT" rev-parse --short HEAD) $(git -C "$ROOT" log -1 --format=%s) | memlock limit $(ulimit -l) KiB"

podman run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups \
  --security-opt label=disable \
  --security-opt seccomp="$ROOT/bench/seccomp-radiance.json" \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  --network=host \
  -v "$MODEL_DIR":/models:ro \
  -v "$ROOT/bench":/bench:ro \
  -e RADIANCE_API_KEY=f16-key \
  ${RAD_EXTRA_ENV:+$(for kv in $RAD_EXTRA_ENV; do printf '  -e %s ' "$kv"; done)} \
  "$IMAGE" --config "$MARKER" >/dev/null || { say "podman run failed"; exit 1; }

watchdog "$NAME" "$RUN_ID" "$SINCE" &
WD=$!

# Health, the image the tag actually holds, and the two lines the mechanism is claimed from: the
# heat engine's warm-start line and the activation arena's lend.
python3 - "$NAME" "$DIR" "$RUN_ID" "$MARKER" <<'PY'
import json, subprocess, sys, time, urllib.request
name, d, run_id, marker = sys.argv[1:5]
deadline = time.time() + 300
while time.time() < deadline:
    if subprocess.check_output(["podman", "inspect", "-f", "{{.State.Running}}", name], text=True).strip() != "true":
        raise SystemExit("container exited before ready")
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        time.sleep(0.5)
else:
    raise SystemExit("server did not become ready")

img = subprocess.check_output(
    ["podman", "inspect", "--format", "{{.Image}}", name], text=True).strip()
common = dict(run_id=run_id, container=name, image=img, marker=marker,
              utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
subprocess.run(["podman", "inspect", "--format", "{{json .Config.Labels}}", name],
               stdout=open("%s/%s-image-labels.json" % (d, run_id), "w"))
log = subprocess.run(["podman", "logs", name], capture_output=True, text=True)
text = (log.stdout or "") + (log.stderr or "")
with open("%s/%s-sysinfo.txt" % (d, run_id), "w") as f:
    for line in text.splitlines():
        if "warm start from the profile" in line or "activation arena: lends" in line \
           or "pinned range" in line or "memlock" in line or "heat engine:" in line:
            f.write(line + "\n")
print(json.dumps(common))
PY
[ $? -ne 0 ] && { say "boot did not reach ready"; kill "$WD" 2>/dev/null; exit 1; }

say "--- $RUN_ID ready: $(grep -c "warm start from the profile" "$DIR/${RUN_ID}-sysinfo.txt" 2>/dev/null) warm-start line(s), $(grep -oE "experts seeded, hottest heat [0-9.]+" "$DIR/${RUN_ID}-sysinfo.txt" 2>/dev/null | head -1) ---"

# Host context while the run happens, so the SUMMARY does not have to guess.
{ date -u; echo "-- free -m"; free -m; echo "-- loadavg"; cat /proc/loadavg;
  echo "-- swap"; swapon --show; echo "-- vmstat"; grep -E "pswpin|pswpout|pgmajfault" /proc/vmstat;
  echo "-- vram_gib $(vram_gib)"; echo "-- junc $(junction_c)C"; } > "$DIR/${RUN_ID}-host.txt" 2>&1

RADIANCE_API_KEY=f16-key python3 "$DIR/bench-f16.py" \
  --label "$RUN_ID" --reps "$REPS" \
  --out "$DIR/${RUN_ID}-results.json" \
  | tee "$DIR/${RUN_ID}-bench.log"
RC=${PIPESTATUS[0]}

kill "$WD" 2>/dev/null || true
wait "$WD" 2>/dev/null || true
{ date -u; echo "-- free -m"; free -m; echo "-- vmstat"; grep -E "pswpin|pswpout|pgmajfault" /proc/vmstat; } >> "$DIR/${RUN_ID}-host.txt"

podman stop -t 120 "$NAME" >/dev/null 2>&1 || true
sleep 1
podman logs "$NAME" > "$DIR/${RUN_ID}-server.log" 2>&1
journalctl -k --since "$SINCE" > "$DIR/${RUN_ID}-dmesg-tail.log" 2>&1 || true

say "=== $RUN_ID done rc=$RC (VRAM=$(vram_gib) GiB, junc=$(junction_c)C, peak_junc=$(cat "$DIR/${RUN_ID}-peak-temp.txt" 2>/dev/null || echo NA)C) ==="
if [ -f "$DIR/WATCHDOG_ABORT" ]; then say "ABORT: watchdog triggered during $RUN_ID"; exit 99; fi
exit "$RC"
