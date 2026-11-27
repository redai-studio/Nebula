import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("setsid") is None,
    reason="Nebula launcher requires Linux process groups and procfs",
)
@pytest.mark.parametrize("auto_services", [False, True])
def test_nebula_launcher_owns_cleanup_and_refuses_duplicate_launch(tmp_path, auto_services):
    launcher = Path(__file__).resolve().parents[3] / "examples/launch_single_node.sh"
    dummy = tmp_path / "dummy-python"
    dummy.write_text(f'#!/bin/sh\nif [ "$1" = "-" ]; then exec "{sys.executable}" "$@"; fi\nsleep 60 &\nwait\n')
    dummy.chmod(0o755)
    env = {
        **os.environ,
        "PY": str(dummy),
        "MODEL": str(tmp_path / "model with spaces"),
        "SERVED": "dummy model",
        "LOGDIR": str(tmp_path / "logs"),
        "NIXL_PLUGIN_DIR": str(tmp_path),
        "LD_LIBRARY_PATH": str(tmp_path),
        "ETCD_ENDPOINTS": "http://127.0.0.1:12379",
        "NATS_SERVER": "nats://127.0.0.1:14222",
        "N_PREFILL": "1",
    }
    if auto_services:
        for key in ("ETCD_ENDPOINTS", "NATS_SERVER"):
            env.pop(key)
        ports = []
        for _ in range(3):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                ports.append(str(sock.getsockname()[1]))
        env.update(ETCD_PORT=ports[0], ETCD_PEER_PORT=ports[1], NATS_PORT=ports[2], DISCOVERY_HOST="localhost")
        binary = tmp_path / "service"
        binary.write_text(f'''#!{sys.executable}
import http.server, ipaddress, socketserver, sys, urllib.parse
if 'etcd' in sys.argv[0]:
    url = urllib.parse.urlsplit(sys.argv[sys.argv.index('--listen-client-urls') + 1])
    ipaddress.ip_address(url.hostname)
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{{"health":"true"}}')
    http.server.HTTPServer((url.hostname, url.port), Handler).serve_forever()
else:
    host = sys.argv[sys.argv.index('-a') + 1]; port = int(sys.argv[sys.argv.index('-p') + 1])
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.wfile.write(b'INFO {{}}\\r\\n'); self.wfile.flush()
            while line := self.rfile.readline():
                if line.strip() == b'PING': self.wfile.write(b'PONG\\r\\n'); self.wfile.flush()
    socketserver.TCPServer((host, port), Handler).serve_forever()
''')
        binary.chmod(0o755)
        for name in ("etcd", "nats-server"):
            (tmp_path / name).symlink_to(binary)
        env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    # Its argv matches the old global pkill pattern, but it belongs to this test.
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "dynamo.frontend"],
        start_new_session=True,
    )
    tracked = []
    pid_dir = Path(env["LOGDIR"]) / ".nebula-pids"
    try:
        launched = subprocess.run(
            ["bash", str(launcher)],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert launched.returncode == 0, launched.stderr
        records = {p.name: p.read_text() for p in pid_dir.glob("*.pid")}
        tracked = [int(record.split()[0]) for record in records.values()]
        expected = {"frontend.pid", "prefill-0.pid", "decode.pid"}
        if auto_services:
            expected |= {"etcd.pid", "nats.pid"}
            assert (pid_dir / "services.env").is_file()
        assert set(records) == expected
        deadline = time.monotonic() + 5
        while any(os.getpgid(pid) != pid for pid in tracked):
            assert time.monotonic() < deadline, "workers did not create process groups"
            time.sleep(0.01)
        duplicate = subprocess.run(
            ["bash", str(launcher)],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert duplicate.returncode != 0
        assert {p.name: p.read_text() for p in pid_dir.glob("*.pid")} == records
        stopped = subprocess.run(
            ["bash", str(launcher), "down"],
            env={"PATH": os.environ["PATH"], "LOGDIR": env["LOGDIR"]},
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert stopped.returncode == 0, stopped.stderr
        assert not pid_dir.exists()
        assert unrelated.poll() is None
        for pid in tracked:
            deadline = time.monotonic() + 5
            while Path(f"/proc/{pid}/stat").exists():
                try:
                    state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0]
                except FileNotFoundError:
                    break
                if state == "Z":
                    break
                assert time.monotonic() < deadline, (
                    f"tracked worker {pid} still running"
                )
                time.sleep(0.01)
    finally:
        tracked.extend(int(p.read_text().split()[0]) for p in pid_dir.glob("*.pid"))
        for pid in set(tracked):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        unrelated.kill()
        unrelated.wait(timeout=5)


def test_services_reject_partial_external_configuration(tmp_path):
    launcher = Path(__file__).resolve().parents[3] / "examples/launch_single_node.sh"
    env = dict(os.environ, LOGDIR=str(tmp_path), ETCD_ENDPOINTS="http://control:2379")
    env.pop("NATS_SERVER", None)
    result = subprocess.run(["bash", str(launcher), "services"], env=env, check=False,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "both ETCD_ENDPOINTS and NATS_SERVER" in result.stderr
    assert not (tmp_path / ".nebula-pids").exists()


def test_frontend_reuses_generated_urls_and_cleans_owned_services_after_failure(tmp_path):
    source = Path(__file__).resolve().parents[3] / "examples/launch_multi_node.sh"
    launcher = tmp_path / source.name
    launcher.write_text(source.read_text())
    (tmp_path / "launch_single_node.sh").write_text('''#!/bin/bash
if [[ "$1" == services ]]; then
  mkdir -p "$LOGDIR/.nebula-pids"
  printf 'export ETCD_ENDPOINTS=http://owned:2379\\nexport NATS_SERVER=nats://owned:4222\\n' > "$LOGDIR/.nebula-pids/services.env"
else
  touch "$LOGDIR/stopped"
fi
''')
    dummy = tmp_path / "python"
    dummy.write_text('#!/bin/sh\nprintf "%s\\n" "$ETCD_ENDPOINTS" "$NATS_SERVER"\nexit 7\n')
    dummy.chmod(0o755)
    env = dict(os.environ, LOGDIR=str(tmp_path), PY=str(dummy))
    for key in ("ETCD_ENDPOINTS", "NATS_SERVER"):
        env.pop(key, None)
    result = subprocess.run(["bash", str(launcher), "frontend"], env=env, check=False,
                            capture_output=True, text=True)
    assert result.returncode == 7, result.stderr
    assert result.stdout.splitlines() == ["http://owned:2379", "nats://owned:4222"]
    assert (tmp_path / "stopped").exists()


def test_role_launcher_preserves_addresses_and_native_arguments(tmp_path):
    launcher = Path(__file__).resolve().parents[3] / "examples/launch_multi_node.sh"
    dummy = tmp_path / "python"
    dummy.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    dummy.chmod(0o755)
    env = dict(os.environ, PY=str(dummy), ETCD_ENDPOINTS="http://control:2379",
               NATS_SERVER="nats://control:4222", NAMESPACE="test-ns", MODEL="/model with spaces",
               CUDA_VISIBLE_DEVICES="1", DYN_SYSTEM_PORT="8181", BOOTSTRAP_PORT="9098",
               NIXL_PLUGIN_DIR="/nixl", LD_LIBRARY_PATH="/libs", PIC_ALGORITHM="hypic")
    for role in ("frontend", "prefill", "decode"):
        result = subprocess.run(["bash", str(launcher), role, "--log-level", "warning"],
                                env=env, capture_output=True, text=True, check=True)
        args = result.stdout.splitlines()
        assert args[args.index("--namespace") + 1] == "test-ns"
        assert args[-2:] == ["--log-level", "warning"]
        if role != "frontend":
            assert "--skip-tokenizer-init" in args
            assert args[args.index("--model-path") + 1] == "/model with spaces"
            assert args[args.index("--disaggregation-bootstrap-port") + 1] == "9098"
            assert ("--pic-enable" in args) == (role == "prefill")
            if role == "prefill":
                assert args[args.index("--pic-algorithm") + 1] == "hypic"
                assert "--pic-mode" not in args
