#!/usr/bin/env bash
# serve.sh -- start the OpenVLA transformers deployment on Ascend 910B.
#   ./serve.sh --port P --model PATH --device DEVICE
set -euo pipefail

PORT=""
MODEL=""
DEVICE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$PORT" || -z "$MODEL" || -z "$DEVICE" ]]; then
  echo "usage: serve.sh --port P --model PATH --device DEVICE" >&2
  exit 2
fi

HERE="$(cd "$(dirname "$0")" && pwd)"

# Initialize Ascend before any Python starts: torch loads its NPU backend
# plugin at import, and the plugin needs CANN's libraries on its path.
# KOT_VLA_ENV overrides the toolkit location for a nonstandard install.
TOOLKIT="${KOT_VLA_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
if [[ -f "$TOOLKIT" ]]; then
  # shellcheck disable=SC1090
  source "$TOOLKIT"
elif [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
  echo "[vla-openvla-npu] ${TOOLKIT} is missing; serving with the environment as it is" >&2
else
  echo "[vla-openvla-npu] cannot initialize Ascend: ${TOOLKIT} is missing" >&2
  exit 1
fi

# Scheduling only: the multi-level task queue overlaps the launch of the many
# small ops in the vision towers and the per-token decode steps, and the CPU
# affinity pinning keeps the dispatch threads from migrating between cores.
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=1

# The interpreter by absolute path: the process that starts us may run in a
# Python environment that is not ours. KOT_VLA_PYTHON overrides it.
PY="${KOT_VLA_PYTHON:-/usr/local/python3.12.16/bin/python3.12}"
if [[ ! -x "$PY" ]]; then
  echo "[vla-openvla-npu] no interpreter at $PY; set KOT_VLA_PYTHON" >&2
  exit 1
fi

exec "$PY" "$HERE/serve.py" --port "$PORT" --model "$MODEL" --device "$DEVICE"
