#!/bin/bash
set -euo pipefail
LABEL="$1"
CONFIG="$2"
DIR="/tmp/radiance-bench/f3-p2"
NAME="radiance-f3p2-${LABEL}"
cleanup() {
  podman logs "$NAME" > "$DIR/${LABEL}-config.log" 2>&1 || true
  podman rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT
podman rm -f "$NAME" >/dev/null 2>&1 || true
podman run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups \
  --security-opt label=disable \
  --security-opt seccomp=/tmp/radiance-bench/f3-p2/seccomp-radiance.json \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  --network=host \
  -v /home/vicio/models/radiance/qwen4-35b-a3b-iq4r-v4-df2:/models:ro \
  -v /tmp/radiance-bench/f3-p2:/bench:rw \
  localhost/radiance:gfx1030 --config "/bench/${CONFIG}" >/dev/null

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
                print("server ready")
                raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        time.sleep(0.5)
raise SystemExit("server did not become ready")
PY

python3 /tmp/radiance-bench/p3/bench-p3.py --label "$LABEL" --out "$DIR/${LABEL}-results.json" | tee "$DIR/${LABEL}-bench.log"

podman stop -t 120 "$NAME" >/dev/null
sleep 1
podman logs "$NAME" > "$DIR/${LABEL}-config.log" 2>&1
podman rm -f "$NAME" >/dev/null
trap - EXIT
echo "done $LABEL"
