#!/bin/bash
set -euo pipefail
LABEL="$1"
CONTENDER="$2"
DIR="/tmp/radiance-bench/f3-p3"
NAME="radiance-f3p3-${LABEL}"
case "$CONTENDER" in
  iq3r)
    MODEL_DIR="/home/vicio/models/radiance/qwen4-35b-a3b-iq3r-v4"
    BENCH="$DIR/bench-iq3r.py"
    BASE_CFG="$DIR/config-iq3r.yaml"
    ;;
  iq4r)
    MODEL_DIR="/home/vicio/models/radiance/qwen4-35b-a3b-iq4r-v4-df2"
    BENCH="$DIR/bench-iq4r.py"
    BASE_CFG="$DIR/config-iq4r.yaml"
    ;;
  *)
    echo "unknown contender: $CONTENDER" >&2
    exit 2
    ;;
esac
CFG="$DIR/${LABEL}-config.yaml"
sed "s|__LABEL__|${LABEL}|g" "$BASE_CFG" > "$CFG"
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
  --security-opt seccomp="$DIR/seccomp-radiance.json" \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  --network=host \
  -v "$MODEL_DIR":/models:ro \
  -v "$DIR":/bench:rw \
  localhost/radiance:gfx1030 --config "/bench/${LABEL}-config.yaml" >/dev/null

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

python3 "$BENCH" --label "$LABEL" --out "$DIR/${LABEL}-results.json" | tee "$DIR/${LABEL}-bench.log"

podman stop -t 120 "$NAME" >/dev/null
sleep 1
podman logs "$NAME" > "$DIR/${LABEL}-config.log" 2>&1
podman rm -f "$NAME" >/dev/null
trap - EXIT
echo "done $LABEL"
