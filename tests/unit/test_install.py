"""Installer safety and native-library wiring without a GPU or external builds."""
import hashlib
import importlib.util
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "tools" / "install.py"
ATTENTION_SOURCE = Path("python/nebula/integrations/sglang/attention/csrc")


@pytest.fixture
def installer():
    assert SCRIPT.is_file(), "unified installer is missing"
    spec = importlib.util.spec_from_file_location("nebula_install", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def service_downloads(installer, monkeypatch):
    services = json.loads((ROOT / "requirements/versions.json").read_text())["services"]
    archives = {}
    for name, service in services.items():
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for member, data in [("../../outside", b"unwanted"),
                                 (service["member"], f"{name} executable".encode()),
                                 ("other/" + name, b"wrong executable")]:
                entry = tarfile.TarInfo(member)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
        archives[service["url"]] = buffer.getvalue()
        service["sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
    monkeypatch.setattr(installer, "urlopen", lambda url, **kw: io.BytesIO(archives[url]))
    return services


def test_services_install_only_selected_executables(installer, service_downloads, tmp_path):
    destination = tmp_path / "venv/bin"
    installer.install_services(service_downloads, destination)
    assert sorted(item.name for item in destination.iterdir()) == ["etcd", "nats-server"]
    for name in ("etcd", "nats-server"):
        assert (destination / name).read_bytes() == f"{name} executable".encode()
        assert (destination / name).stat().st_mode & 0o111 == 0o111
    assert not (tmp_path / "outside").exists()


def test_service_checksum_failure_preserves_existing_binary(installer, service_downloads, tmp_path):
    destination = tmp_path / "bin"
    destination.mkdir()
    (destination / "etcd").write_text("existing executable")
    service_downloads["etcd"]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="SHA256"):
        installer.install_services({"etcd": service_downloads["etcd"]}, destination)
    assert (destination / "etcd").read_text() == "existing executable"


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, None])
def test_service_requires_regular_selected_member(installer, monkeypatch, tmp_path, kind):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        if kind is not None:
            member = tarfile.TarInfo("release/etcd")
            member.type = kind
            member.linkname = "../../outside"
            archive.addfile(member)
    data = buffer.getvalue()
    monkeypatch.setattr(installer, "urlopen", lambda *a, **kw: io.BytesIO(data))
    service = {"url": "https://example.org/etcd.tar.gz", "member": "release/etcd",
               "sha256": hashlib.sha256(data).hexdigest()}
    with pytest.raises(RuntimeError, match="executable"):
        installer.install_services({"etcd": service}, tmp_path / "bin")
    assert not (tmp_path / "bin/etcd").exists()


def test_service_dry_run_does_not_download_or_create_files(installer, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(installer, "urlopen", lambda *a, **kw: pytest.fail("download during dry-run"))
    services = {"etcd": {"url": "https://example.org/etcd.tar.gz", "member": "release/etcd", "sha256": "0" * 64}}
    installer.install_services(services, tmp_path / "venv/bin", dry_run=True)
    assert not (tmp_path / "venv").exists()
    assert "https://example.org/etcd.tar.gz" in capsys.readouterr().out


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "origin"
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.name", "Installer Test")
    git(path, "config", "user.email", "test@example.org")
    (path / "version").write_text("frozen")
    git(path, "add", ".")
    git(path, "commit", "-qm", "frozen")
    commit = git(path, "rev-parse", "HEAD")
    (path / "version").write_text("later")
    git(path, "commit", "-qam", "later")
    return {"repository": str(path), "commit": commit}


def test_dry_run_shows_pinned_builds_without_creating_environment(tmp_path):
    target = tmp_path / "environment with spaces"
    result = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--venv", str(target)],
                            check=False, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert not target.exists()
    assert "maturin" in result.stdout and "--release" in result.stdout
    assert "[patch.crates-io]" in result.stdout and "nebula-dynamo = { path =" in result.stdout
    assert "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=" in result.stdout
    assert "--reinstall-package sglang-kernel" in result.stdout
    assert str(ROOT / ATTENTION_SOURCE) in result.stdout
    assert str(target / "build/pic_attention") in result.stdout
    assert "--target nebula_rowcut nebula_bitmap --parallel" in result.stdout
    assert "--component nebula_rowcut --prefix" in result.stdout
    assert "--component nebula_bitmap --prefix" in result.stdout
    assert "import sgl_kernel.flash_attn" in result.stdout
    assert "load_rowcut()" in result.stdout
    assert "load_bitmap_tail()" in result.stdout
    assert "SGL_KERNEL_ENABLE_FA3" not in result.stdout
    assert "sgl_kernel.rowcut_ops" not in result.stdout
    assert "etcd-v3.5.34-linux-amd64.tar.gz" in result.stdout
    assert "nats-server-v2.14.8-linux-amd64.tar.gz" in result.stdout


def test_checkout_uses_frozen_commit_instead_of_branch_head(installer, source, tmp_path):
    destination = tmp_path / "managed"
    installer.checkout(source, destination)
    assert git(destination, "rev-parse", "HEAD") == source["commit"]
    assert (destination / "version").read_text() == "frozen"


def test_checkout_preserves_user_changes(installer, source, tmp_path):
    destination = tmp_path / "managed"
    installer.checkout(source, destination)
    (destination / "version").write_text("user change")
    with pytest.raises(RuntimeError, match="changes"):
        installer.checkout(source, destination)
    assert (destination / "version").read_text() == "user change"


def test_checkout_accepts_git_transport_url_rewrites(installer, source, tmp_path):
    destination = tmp_path / "managed"
    installer.checkout(source, destination)
    git(destination, "config", f"url.file://{source['repository']}.insteadOf", source["repository"])
    installer.checkout(source, destination)
    assert git(destination, "rev-parse", "HEAD") == source["commit"]


def test_checkout_rejects_non_repository_directory(installer, source, tmp_path):
    destination = tmp_path / "managed"
    destination.mkdir()
    (destination / "keep").write_text("user data")
    with pytest.raises(RuntimeError):
        installer.checkout(source, destination)
    assert (destination / "keep").read_text() == "user data"


def test_failed_build_command_stops_installation(installer):
    with pytest.raises(subprocess.CalledProcessError):
        installer.run([sys.executable, "-c", "raise SystemExit(7)"])


def test_existing_non_environment_is_preserved_before_any_commands(installer, tmp_path, monkeypatch):
    (tmp_path / "keep").write_text("user data")
    monkeypatch.setattr(installer, "run", lambda *a, **kw: pytest.fail("ran before checking target"))
    with pytest.raises(SystemExit) as error:
        installer.main(["--venv", str(tmp_path)])
    assert error.value.code == 2
    assert (tmp_path / "keep").read_text() == "user data"


def test_runtime_paths_select_cuda13_and_preserve_existing_library_aliases(installer, monkeypatch, tmp_path):
    from importlib import metadata

    files = [".nixl_cu13.mesonpy.libs/libnixl_capi.so",
             ".nixl_cu13.mesonpy.libs/plugins/libbackend_ucx.so",
             "nixl_cu13.libs/libucp-abcdef.so.0.0.0", "nixl_cu13.libs/libucs-abcdef.so.0.0.0"]
    for item in files:
        path = tmp_path / item
        path.parent.mkdir(exist_ok=True)
        path.touch()

    class Distribution:
        def __init__(self, files):
            self.files = files

        def locate_file(self, item):
            return tmp_path / item

    def distribution(name):
        assert name in ("nixl-cu13", "torch")
        return Distribution(files if name == "nixl-cu13" else [])

    monkeypatch.setattr(metadata, "distribution", distribution)
    paths = installer.runtime_paths()
    alias = tmp_path / "nixl_cu13.libs/libucp.so.0"
    assert alias.resolve() == tmp_path / files[2]
    assert str(tmp_path / ".nixl_cu13.mesonpy.libs") in paths["LD_LIBRARY_PATH"]
    assert str(tmp_path / "torch/lib") in paths["LD_LIBRARY_PATH"]
    assert paths["NIXL_PLUGIN_DIR"] == str(tmp_path / ".nixl_cu13.mesonpy.libs/plugins")
    assert installer.runtime_paths() == paths
    alias.unlink()
    alias.write_text("other library")
    with pytest.raises(RuntimeError, match="alias"):
        installer.runtime_paths()
    assert alias.read_text() == "other library"


def test_installer_exports_native_paths_for_builds_and_activated_workers(installer, service_downloads, monkeypatch, tmp_path):
    target = tmp_path / "runtime"
    paths = {"LD_LIBRARY_PATH": str(tmp_path / "libraries"), "NIXL_PLUGIN_DIR": str(tmp_path / "plugins")}
    build_environments = []

    def run(command, *, cwd=None, env=None, **kwargs):
        if command[:2] == ["uv", "venv"]:
            (target / "bin").mkdir(parents=True)
            (target / "bin/activate").write_text(":\n")
        if command[0] == "nvcc":
            return "Cuda compilation tools, release 13.0, V13.0.88"
        if kwargs.get("capture"):
            if "sysconfig.get_path" in str(command[-1]):
                return json.dumps([str(target / "torch/share/cmake"), str(target / "site-packages")])
            return json.dumps(paths)
        if Path(command[0]).name == "maturin":
            wheels = command[command.index("--out") + 1]
            wheels.mkdir(parents=True)
            (wheels / "ai_dynamo_runtime-test.whl").touch()
        if env:
            build_environments.append(env)
        return ""

    monkeypatch.setattr(installer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(installer.shutil, "which", lambda tool: "/cuda-13/bin/nvcc" if tool == "nvcc" else "/bin/tool")
    monkeypatch.setattr(installer, "run", run)
    monkeypatch.setattr(installer, "checkout", lambda *a, **kw: None)
    project = tmp_path / "project"
    (project / "requirements").mkdir(parents=True)
    (project / ATTENTION_SOURCE).mkdir(parents=True)
    for patch_name in ("fa3-rowcut.patch", "fa3-packgqa-mask.patch"):
        path = ATTENTION_SOURCE / patch_name
        (project / path).write_bytes((ROOT / path).read_bytes())
    versions = json.loads((ROOT / "requirements/versions.json").read_text())
    versions["services"] = service_downloads
    (project / "requirements/versions.json").write_text(json.dumps(versions))
    (project / "requirements/runtime.txt").write_text((ROOT / "requirements/runtime.txt").read_text())
    monkeypatch.setattr(installer, "ROOT", project)
    installer.main(["--venv", str(target)])
    assert (target / "bin/etcd").read_bytes() == b"etcd executable"
    assert (target / "bin/nats-server").read_bytes() == b"nats-server executable"
    assert all(env["NIXL_PLUGIN_DIR"] == paths["NIXL_PLUGIN_DIR"] for env in build_environments)
    assert all(env["CUDA_HOME"] == "/cuda-13" for env in build_environments)
    cargo_home = target / "build/cargo"
    assert build_environments[-1]["CARGO_HOME"] == str(cargo_home)
    cargo_config = (cargo_home / "config.toml").read_text()
    assert "[patch.crates-io]" in cargo_config
    assert f'nebula-dynamo = {{ path = {json.dumps(str(project / "crates/nebula-dynamo"))} }}' in cargo_config
    assert f'dynamo-runtime = {{ path = {json.dumps(str(target / "src/dynamo/lib/runtime"))} }}' in cargo_config
    activation = shlex.quote(str(target / "bin/activate-nebula"))
    result = subprocess.check_output(["bash", "-c", f'. {activation}; printf "%s\\n" "$LD_LIBRARY_PATH" "$NIXL_PLUGIN_DIR" "$CUDA_HOME" "${{PATH%%:*}}"'],
                                     env={"PATH": "/usr/bin:/bin"}, text=True)
    assert result.splitlines() == [paths["LD_LIBRARY_PATH"], paths["NIXL_PLUGIN_DIR"], "/cuda-13", "/cuda-13/bin"]
