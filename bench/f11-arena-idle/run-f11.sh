#!/bin/bash
set -euo pipefail
RUN_ID="$1"
IMAGE="$2"
REPS="${3:-2}"
DIR="/tmp/radiance-bench/f11-arena-idle"
NAME="radiance-f11-${RUN_ID}"
MODEL_DIR="/home/vicio/models/radiance/qwen4-35b-a3b-iq4r-v4-df2"

cp -n /tmp/radiance-bench/f8-pair2/config.yaml "$DIR/"
cp -n /tmp/radiance-bench/f8-pair2/seccomp-radiance.json "$DIR/"
cp -n /tmp/radiance-bench/f8-pair2/qwen4-df2.eprof "$DIR/"

cleanup() {
  podman logs "$NAME" > "$DIR/${RUN_ID}-server.log" 2>&1 || true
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
  -e RADIANCE_API_KEY=f11-key \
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

RADIANCE_API_KEY=f11-key python3 "$DIR/bench-f11.py" \
  --label "$RUN_ID" --reps "$REPS" --out "$DIR/${RUN_ID}-results.json" \
  | tee "$DIR/${RUN_ID}-bench.log"

podman stop -t 120 "$NAME" >/dev/null
sleep 1
podman logs "$NAME" > "$DIR/${RUN_ID}-server.log" 2>&1
podman rm -f "$NAME" >/dev/null
trap - EXIT
echo "done $RUN_ID"
