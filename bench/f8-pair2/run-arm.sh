#!/bin/bash
set -euo pipefail
RUN_ID="$1"
IMAGE="$2"
DIR="/tmp/radiance-bench/f8-pair2"
NAME="radiance-f8-${RUN_ID}"
MODEL_DIR="/home/vicio/models/radiance/qwen4-35b-a3b-iq4r-v4-df2"

read_temps() {
  for p in /sys/class/drm/card*/device/hwmon/hwmon*/temp*_label; do
    [ -f "$p" ] && echo "$(cat "$p"): $(awk -v v="$(cat "${p%_label}_input")" 'BEGIN{printf "%.1fC", v/1000}')"
  done
}

{
  echo "=== timestamp before $RUN_ID ==="
  date -Iseconds
  echo "=== uptime before $RUN_ID ==="
  uptime
  echo "=== free -m before $RUN_ID ==="
  free -m
  echo "=== vram_used_bytes before $RUN_ID ==="
  cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null || true
  echo "=== temps before $RUN_ID ==="
  read_temps
} > "$DIR/${RUN_ID}-sysinfo.txt"

cleanup() {
  podman logs "$NAME" > "$DIR/${RUN_ID}-server.log" 2>&1 || true
  journalctl -k -n 200 > "$DIR/${RUN_ID}-dmesg-tail.log" 2>&1 || true
  podman rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

podman rm -f "$NAME" >/dev/null 2>&1 || true
podman run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups \
  --security-opt label=disable \
  --security-opt seccomp="$DIR/seccomp-radiance.json" \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  --network=host \
  -v "$MODEL_DIR":/models:ro \
  -v "$DIR":/bench:rw \
  -e RADIANCE_API_KEY=f8-pair2-key \
  "$IMAGE" --config /bench/config.yaml >/dev/null

python3 - "$NAME" <<'PY'
import sys, time, urllib.request, subprocess
name = sys.argv[1]
deadline = time.time() + 300
while time.time() < deadline:
    running = subprocess.check_output(["podman", "inspect", "-f", "{{.State.Running}}", name], text=True).strip()
    if running != "true":
        raise SystemExit("container exited before ready")
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
            if r.status == 200:
                print("server ready", flush=True)
                raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        time.sleep(0.5)
raise SystemExit("server did not become ready")
PY

python3 "$DIR/bench-iq4r.py" --label "$RUN_ID" --out "$DIR/${RUN_ID}-results.json" | tee "$DIR/${RUN_ID}-bench.log"

podman stop -t 120 "$NAME" >/dev/null
sleep 1
podman logs "$NAME" > "$DIR/${RUN_ID}-server.log" 2>&1
journalctl -k -n 200 > "$DIR/${RUN_ID}-dmesg-tail.log" 2>&1 || true
podman rm -f "$NAME" >/dev/null
trap - EXIT

{
  echo "=== timestamp after $RUN_ID ==="
  date -Iseconds
  echo "=== vram_used_bytes after $RUN_ID ==="
  cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null || true
  echo "=== temps after $RUN_ID ==="
  read_temps
} >> "$DIR/${RUN_ID}-sysinfo.txt"

echo "done $RUN_ID"
