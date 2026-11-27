#!/bin/bash
# Start a single-host PIC cluster; stop only its recorded processes with "down".
set -u
# Keep background children out of separate shell job-control process groups;
# setsid then makes each recorded PID the leader of its worker process group.
set +m
LOGDIR="${LOGDIR:-/tmp/nebula-example-$UID}"
PIDDIR="$LOGDIR/.nebula-pids"

if [[ "${1:-}" == down ]]; then
  if [[ ! -d "$PIDDIR" ]]; then
    echo "No deployment tracked in $PIDDIR"
    exit 0
  fi
  if [[ "$(cat "$PIDDIR/boot-id")" != "$(cat /proc/sys/kernel/random/boot_id)" ]]; then
    echo "PID directory belongs to a previous boot; remove $PIDDIR before relaunching" >&2
    exit 1
  fi
  for record in "$PIDDIR"/*.pid; do
    [[ -f "$record" ]] || continue
    read -r pid started < "$record"
    if [[ ! "$pid" =~ ^[1-9][0-9]*$ || ! "$started" =~ ^[0-9]+$ ]]; then
      echo "Invalid PID record: $record" >&2
      exit 1
    fi
    if [[ -r "/proc/$pid/stat" ]]; then
      current=$(awk '{sub(/^.*\) /, ""); print $20}' "/proc/$pid/stat")
      if [[ "$current" != "$started" ]]; then
        echo "PID $pid was reused; refusing to stop it ($record)" >&2
        exit 1
      fi
      kill -9 -- "-$pid" || exit 1
    elif kill -0 -- "-$pid" 2>/dev/null; then
      echo "Group $pid outlived its leader; inspect it before removing $record" >&2
      exit 1
    fi
    rm "$record" || exit 1
  done
  rm -rf -- "$PIDDIR/services" || exit 1
  rm -f -- "$PIDDIR/services.env" || exit 1
  rm "$PIDDIR/boot-id" || exit 1
  rmdir "$PIDDIR" || exit 1
  exit 0
fi

PY="${PY:-python3}"
N_PREFILL="${N_PREFILL:-2}"
DECODE_GPU="${DECODE_GPU:-$N_PREFILL}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${ETCD_ENDPOINTS:-}" && -z "${NATS_SERVER:-}" || -z "${ETCD_ENDPOINTS:-}" && -n "${NATS_SERVER:-}" ]]; then
  echo "Set both ETCD_ENDPOINTS and NATS_SERVER, or unset both for automatic services" >&2
  exit 1
fi
if [[ "${1:-}" != services ]]; then
  : "${MODEL:?Set MODEL to the model directory}"
  [[ "$N_PREFILL" =~ ^[1-9][0-9]*$ && "$DECODE_GPU" =~ ^[0-9]+$ ]] || exit 1
  (( DECODE_GPU >= N_PREFILL )) || { echo "Decode GPU overlaps prefill GPUs" >&2; exit 1; }
  : "${NIXL_PLUGIN_DIR:?Activate the matching NIXL runtime}"
  : "${LD_LIBRARY_PATH:?Activate the matching CUDA/NIXL runtime}"
  [[ "${TP:-1}" == 1 ]] || { echo "Single-node wrapper uses TP1 workers" >&2; exit 1; }
fi
if [[ -z "${ETCD_ENDPOINTS:-}" ]]; then
  for binary in etcd nats-server; do
    command -v "$binary" >/dev/null || { echo "Run tools/install.py to install $binary" >&2; exit 1; }
  done
fi
command -v setsid >/dev/null || { echo "Linux setsid is required" >&2; exit 1; }
[[ -r /proc/sys/kernel/random/boot_id ]] || exit 1
mkdir -p "$LOGDIR" || exit 1
mkdir "$PIDDIR" || { echo "Deployment already tracked; run down first" >&2; exit 1; }
cat /proc/sys/kernel/random/boot_id > "$PIDDIR/boot-id" || exit 1
export PY LOGDIR
trap 'status=$?; if ((status)); then LOGDIR="$LOGDIR" bash "$SCRIPT_DIR/launch_single_node.sh" down; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launch() {
  local name="$1" pid started
  shift
  nohup setsid "$@" > "$LOGDIR/$name.log" 2>&1 < /dev/null &
  pid=$!
  started=$(awk '{sub(/^.*\) /, ""); print $20}' "/proc/$pid/stat") || return 1
  if ! printf '%s %s\n' "$pid" "$started" > "$PIDDIR/$name.pid"; then
    kill -9 -- "-$pid" 2>/dev/null
    return 1
  fi
  disown
}

if [[ -z "${ETCD_ENDPOINTS:-}" ]]; then
  DISCOVERY_HOST="${DISCOVERY_HOST:-${DYN_SYSTEM_HOST:-127.0.0.1}}"
  ETCD_PORT="${ETCD_PORT:-2379}"; ETCD_PEER_PORT="${ETCD_PEER_PORT:-2380}"; NATS_PORT="${NATS_PORT:-4222}"
  export ETCD_ENDPOINTS="http://$DISCOVERY_HOST:$ETCD_PORT" NATS_SERVER="nats://$DISCOVERY_HOST:$NATS_PORT"
  # Check availability before launching; an existing server is never adopted or stopped.
  BIND_HOST=$("$PY" - "$DISCOVERY_HOST" "$ETCD_PORT" "$ETCD_PEER_PORT" "$NATS_PORT" <<'PY'
import socket, sys
host = socket.gethostbyname(sys.argv[1])
for address, port in ((host, sys.argv[2]), ('127.0.0.1', sys.argv[3]), (host, sys.argv[4])):
    with socket.socket() as sock:
        sock.bind((address, int(port)))
print(host)
PY
  ) || exit 1
  launch etcd etcd --name nebula-example --data-dir "$PIDDIR/services/etcd" \
    --listen-client-urls "http://$BIND_HOST:$ETCD_PORT" --advertise-client-urls "$ETCD_ENDPOINTS" \
    --listen-peer-urls "http://127.0.0.1:$ETCD_PEER_PORT" \
    --initial-advertise-peer-urls "http://127.0.0.1:$ETCD_PEER_PORT" \
    --initial-cluster "nebula-example=http://127.0.0.1:$ETCD_PEER_PORT" || exit 1
  launch nats nats-server -a "$BIND_HOST" -p "$NATS_PORT" -js -sd "$PIDDIR/services/nats" || exit 1
  "$PY" - "$ETCD_ENDPOINTS" "$NATS_SERVER" "$PIDDIR" <<'PY' || exit 1
import json, os, pathlib, socket, sys, time, urllib.parse, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
nats = urllib.parse.urlsplit(sys.argv[2])
deadline = time.monotonic() + 30
while True:
    for name in ('etcd', 'nats'):
        pid = int((pathlib.Path(sys.argv[3]) / (name + '.pid')).read_text().split()[0])
        os.kill(pid, 0)
    try:
        with opener.open(sys.argv[1] + '/health', timeout=1) as response:
            assert json.load(response)['health'] in ('true', True)
        with socket.create_connection((nats.hostname, nats.port), timeout=1) as connection:
            stream = connection.makefile('rb')
            assert stream.readline().startswith(b'INFO ')
            connection.sendall(b'CONNECT {"verbose":false}\r\nPING\r\n')
            assert stream.readline().strip() == b'PONG'
        break
    except (OSError, ValueError, AssertionError):
        if time.monotonic() >= deadline:
            raise RuntimeError('etcd/NATS not ready; inspect etcd.log and nats.log')
        time.sleep(0.1)
PY
fi
export ETCD_ENDPOINTS NATS_SERVER
printf 'export ETCD_ENDPOINTS=%q\nexport NATS_SERVER=%q\n' "$ETCD_ENDPOINTS" "$NATS_SERVER" > "$PIDDIR/services.env" || exit 1
if [[ "${1:-}" == services ]]; then
  echo "Started discovery services. Addresses: $PIDDIR/services.env"
  exit 0
fi

launch frontend env DYN_SYSTEM_PORT=8080 bash "$SCRIPT_DIR/launch_multi_node.sh" frontend || exit 1
for ((i=0; i<N_PREFILL; i++)); do
  launch "prefill-$i" env CUDA_VISIBLE_DEVICES="$i" DYN_SYSTEM_PORT="$((8081+i))" \
    BOOTSTRAP_PORT="$((8998+i))" bash "$SCRIPT_DIR/launch_multi_node.sh" prefill "$@" || exit 1
done
launch decode env CUDA_VISIBLE_DEVICES="$DECODE_GPU" DYN_SYSTEM_PORT="$((8081+N_PREFILL))" \
  BOOTSTRAP_PORT="$((8998+N_PREFILL))" bash "$SCRIPT_DIR/launch_multi_node.sh" decode "$@" || exit 1
echo "Started frontend + $N_PREFILL prefill + 1 decode. Logs: $LOGDIR"
echo "Wait for model registration, then use online.py --distributed."
echo "Stop: LOGDIR=\"$LOGDIR\" bash \"$0\" down"
