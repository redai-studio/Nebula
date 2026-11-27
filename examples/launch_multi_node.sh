#!/bin/bash
# Run one role in the foreground; use the same namespace/discovery on every node.
set -euo pipefail
ROLE="${1:?Usage: launch_multi_node.sh frontend|prefill|decode [native arguments]}"
shift
case "$ROLE" in frontend|prefill|decode) ;; *) echo "Unknown role: $ROLE" >&2; exit 2;; esac
PY="${PY:-python3}"
NAMESPACE="${NAMESPACE:-nebula-example}"
export SGLANG_PLUGINS=nebula
export PYTHONUNBUFFERED=1

if [[ "$ROLE" == frontend ]]; then
  FRONTEND=("$PY" -m dynamo.frontend --namespace "$NAMESPACE" \
    --router-mode "${ROUTER_MODE:-pic_dynamic_sched}" --http-port "${HTTP_PORT:-8000}" "$@")
  if [[ -z "${ETCD_ENDPOINTS:-}" && -z "${NATS_SERVER:-}" ]]; then
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    export LOGDIR="${LOGDIR:-/tmp/nebula-frontend-$UID}"
    bash "$SCRIPT_DIR/launch_single_node.sh" services
    trap 'LOGDIR="$LOGDIR" bash "$SCRIPT_DIR/launch_single_node.sh" down' EXIT
    source "$LOGDIR/.nebula-pids/services.env"
    "${FRONTEND[@]}" &
    frontend_pid=$!
    trap 'kill -TERM "$frontend_pid" 2>/dev/null || true; wait "$frontend_pid" || true; exit 130' INT
    trap 'kill -TERM "$frontend_pid" 2>/dev/null || true; wait "$frontend_pid" || true; exit 143' TERM
    wait "$frontend_pid"
    exit 0
  fi
  : "${ETCD_ENDPOINTS:?Set both ETCD_ENDPOINTS and NATS_SERVER, or unset both for automatic services}"
  : "${NATS_SERVER:?Set both ETCD_ENDPOINTS and NATS_SERVER, or unset both for automatic services}"
  exec "${FRONTEND[@]}"
fi
: "${ETCD_ENDPOINTS:?Set the frontend's shared etcd URL}"
: "${NATS_SERVER:?Set the frontend's shared NATS URL}"
: "${MODEL:?Set MODEL to the model directory}"
: "${CUDA_VISIBLE_DEVICES:?Select GPUs for this worker}"
: "${DYN_SYSTEM_PORT:?Use a distinct status port for each local worker}"
: "${NIXL_PLUGIN_DIR:?Activate the matching NIXL runtime}"
: "${LD_LIBRARY_PATH:?Activate the matching CUDA/NIXL runtime}"
ARGS=(--model-path "$MODEL" --served-model-name "${SERVED:-$(basename "$MODEL")}" \
  --namespace "$NAMESPACE" --tp "${TP:-1}" --host 0.0.0.0 --page-size 1 \
  --skip-tokenizer-init --chunked-prefill-size -1 --enable-cache-report --mem-fraction-static "${MEM_FRACTION:-0.8}" \
  --cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 4096 \
  --disaggregation-mode "$ROLE" --disaggregation-transfer-backend nixl \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-8998}")
if [[ "$ROLE" == prefill ]]; then
  ARGS+=(--pic-algorithm "${PIC_ALGORITHM:-hypic}")
fi
exec "$PY" -m dynamo.sglang "${ARGS[@]}" "$@"
