"""Build the paired forks and install Nebula in one isolated Linux environment."""
import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from importlib import metadata
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def run(command, *, cwd=None, env=None, dry_run=False, capture=False):
    command = [str(arg) for arg in command]
    print(f"+ {shlex.join(command)}" + (f"  [in {cwd}]" if cwd else ""), flush=True)
    if dry_run:
        return ""
    result = subprocess.run(command, cwd=cwd, env=env, check=True, text=True,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else ""


def checkout(spec, destination, *, dry_run=False):
    if destination.exists() and not dry_run:
        if not (destination / ".git").exists():
            raise RuntimeError(f"Not a managed Git checkout: {destination}")
        if run(["git", "status", "--porcelain"], cwd=destination, capture=True):
            raise RuntimeError(f"Preserve local changes before installing: {destination}")
        origin = run(["git", "config", "--get", "remote.origin.url"], cwd=destination, capture=True)
        if origin != spec["repository"]:
            raise RuntimeError(f"Unexpected source repository: {destination}")
    else:
        if not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth=1",
             spec["repository"], destination], dry_run=dry_run)
    run(["git", "fetch", "--depth=1", "origin", spec["commit"]], cwd=destination, dry_run=dry_run)
    run(["git", "checkout", "--detach", spec["commit"]], cwd=destination, dry_run=dry_run)
    run(["git", "submodule", "update", "--init", "--recursive"], cwd=destination, dry_run=dry_run)


def install_services(services, destination, *, dry_run=False):
    """Install only the checksum-pinned discovery executables into the venv."""
    for name, spec in services.items():
        target = destination / name
        print(f"+ download {spec['url']} (SHA256 {spec['sha256']}) -> {target}", flush=True)
        if dry_run:
            continue
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".nebula-service-", dir=destination) as temporary:
            archive_path = Path(temporary) / "release.tar.gz"
            digest = hashlib.sha256()
            with urlopen(spec["url"], timeout=60) as response, archive_path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != spec["sha256"]:
                raise RuntimeError(f"SHA256 mismatch for {spec['url']}")
            binary = Path(temporary) / name
            with tarfile.open(archive_path, "r:gz") as archive:
                try:
                    member = archive.getmember(spec["member"])
                except KeyError as error:
                    raise RuntimeError(f"Missing executable in {spec['url']}: {spec['member']}") from error
                if not member.isfile():
                    raise RuntimeError(f"Not a regular executable: {spec['member']}")
                with archive.extractfile(member) as source, binary.open("wb") as output:
                    shutil.copyfileobj(source, output)
            binary.chmod(0o755)
            binary.replace(target)


def runtime_paths():
    """Use the CUDA 13 wheel's own C API/UCX libraries, as in Dynamo's image build."""
    nixl = metadata.distribution("nixl-cu13")
    files = [Path(nixl.locate_file(item)).resolve() for item in nixl.files or ()]
    directories = []
    plugins = None
    for stem in ("libucp-", "libucs-", "libnixl_capi.so"):
        matches = [path for path in files if path.is_file() and path.name.startswith(stem)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one CUDA 13 {stem} library, found {matches}")
        target = matches[0]
        if stem == "libnixl_capi.so":
            plugins = target.parent / "plugins"
            if not plugins.is_dir():
                raise RuntimeError(f"Missing CUDA 13 NIXL plugins: {plugins}")
        if stem != "libnixl_capi.so":
            soname = stem[:-1] + ".so." + target.name.split(".so.")[1].split(".")[0]
            alias = target.with_name(soname)
            if alias.exists() or alias.is_symlink():
                if not alias.is_symlink() or alias.resolve() != target:
                    raise RuntimeError(f"Conflicting UCX library alias: {alias}")
            else:
                alias.symlink_to(target.name)
        directories.append(str(target.parent))
    directories.append(str(metadata.distribution("torch").locate_file("torch/lib")))
    return {"LD_LIBRARY_PATH": ":".join(dict.fromkeys(directories)), "NIXL_PLUGIN_DIR": str(plugins)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv", help="target virtual environment")
    parser.add_argument("--dry-run", action="store_true", help="print the build commands without changing files")
    args = parser.parse_args(argv)
    versions = json.loads((ROOT / "requirements/versions.json").read_text())
    runtime = versions["runtime"]
    lock = ROOT / "requirements/runtime.txt"
    for name in ("sglang", "dynamo"):
        if f"# {name}: {versions[name]['commit']}\n" not in lock.read_text():
            parser.error("Regenerate requirements/runtime.txt for the paired fork commits.")
    venv = args.venv.expanduser().resolve()
    python = venv / "bin/python"
    sources = venv / "src"
    sglang, dynamo = sources / "sglang", sources / "dynamo"
    dry = args.dry_run
    cuda_home = None

    if venv.exists() and not dry and not (venv / "pyvenv.cfg").is_file():
        parser.error(f"Not a virtual environment; choose a new --venv path: {venv}")
    if not dry:
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            parser.error("The locked runtime targets Linux x86_64 (Ubuntu 24.04).")
        for tool in ("uv", "git", "rustup", "nvcc", "c++", "cmake", "pkg-config", "protoc"):
            if shutil.which(tool) is None:
                parser.error(f"Install the documented system prerequisite: {tool}")
        cuda = ".".join(runtime["cuda"].split(".")[:2])
        if f"release {cuda}," not in run(["nvcc", "--version"], capture=True):
            parser.error(f"CUDA Toolkit {cuda} is required.")
        cuda_home = str(Path(shutil.which("nvcc")).resolve().parents[1])
    if venv.exists() and not dry:
        run([python, "-c", f"import sys; assert sys.version_info[:2] == {tuple(map(int, runtime['python'].split('.')))!r}, 'Use a new --venv path for Python {runtime['python']}'"])
    else:
        run(["uv", "venv", "--python", runtime["python"], venv], dry_run=dry)

    install_services(versions["services"], venv / "bin", dry_run=dry)
    run(["uv", "pip", "sync", "--python", python, "--no-build",
         "--reinstall-package", "sglang-kernel",
         "--index-strategy", "unsafe-best-match", lock], dry_run=dry)
    for name, destination in (("sglang", sglang), ("dynamo", dynamo)):
        checkout(versions[name], destination, dry_run=dry)
    run(["rustup", "toolchain", "install", runtime["rust"], "--profile", "minimal"], dry_run=dry)

    paths_json = run([python, "-c", f"import json, runpy; print(json.dumps(runpy.run_path({str(Path(__file__).resolve())!r})['runtime_paths']()))"],
                     dry_run=dry, capture=True)
    paths = json.loads(paths_json) if not dry else {"LD_LIBRARY_PATH": "", "NIXL_PLUGIN_DIR": ""}
    env = dict(os.environ, VIRTUAL_ENV=str(venv), RUSTUP_TOOLCHAIN=runtime["rust"],
               CARGO_TARGET_DIR=str(venv / "build/target"),
               PATH=str(venv / "bin") + os.pathsep + os.environ.get("PATH", ""),
               NIXL_PLUGIN_DIR=paths["NIXL_PLUGIN_DIR"],
               LD_LIBRARY_PATH=paths["LD_LIBRARY_PATH"] + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
    stamp = versions["sglang"]["upstream"].removeprefix("v") + "+nebula." + versions["sglang"]["commit"][:8]
    env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG"] = stamp
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
    print(f"SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG={stamp}", flush=True)
    uv = venv / "bin/uv"
    run([uv, "pip", "install", "--python", python, "--no-deps", "--no-build-isolation",
         "--reinstall", "-e", sglang / "python"], env=env, dry_run=dry)

    native_paths = run([python, "-c", "import json, sysconfig, torch; print(json.dumps([torch.utils.cmake_prefix_path, sysconfig.get_path('platlib')]))"],
                       env=env, dry_run=dry, capture=True)
    torch_cmake, platlib = json.loads(native_paths) if not dry else (
        str(venv / "lib" / ("python" + runtime["python"]) / "site-packages/torch/share/cmake"),
        str(venv / "lib" / ("python" + runtime["python"]) / "site-packages"))
    attention_source = ROOT / "python/nebula/integrations/sglang/attention/csrc"
    attention_patches = (attention_source / "fa3-rowcut.patch").read_bytes() + (attention_source / "fa3-packgqa-mask.patch").read_bytes()
    native_build = venv / "build/pic_attention" / hashlib.sha256(attention_patches).hexdigest()[:16]
    run(["cmake", "-S", attention_source, "-B", native_build, "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={torch_cmake}",
         f"-DCMAKE_CUDA_COMPILER={Path(cuda_home) / 'bin/nvcc' if cuda_home else 'nvcc'}"],
        env=env, dry_run=dry)
    components = ("nebula_rowcut", "nebula_bitmap")
    run(["cmake", "--build", native_build, "--target", *components, "--parallel",
         env.get("CMAKE_BUILD_PARALLEL_LEVEL", "2")], env=env, dry_run=dry)
    for component in components:
        run(["cmake", "--install", native_build, "--component", component, "--prefix", platlib],
            env=env, dry_run=dry)

    patches = {
        "nebula-core": ROOT / "crates/nebula-core",
        "nebula-dynamo": ROOT / "crates/nebula-dynamo",
        "dynamo-llm": dynamo / "lib/llm",
        "dynamo-kv-router": dynamo / "lib/kv-router",
        "dynamo-runtime": dynamo / "lib/runtime",
    }
    # The binding is its own Cargo workspace; these patches keep all Rust types paired.
    cargo_home = venv / "build/cargo"
    cargo_config = "[patch.crates-io]\n" + "".join(
        f"{crate} = {{ path = {json.dumps(str(path))} }}\n" for crate, path in patches.items()
    )
    print(f"+ write {cargo_home / 'config.toml'}\n{cargo_config}", flush=True)
    if not dry:
        cargo_home.mkdir(parents=True, exist_ok=True)
        (cargo_home / "config.toml").write_text(cargo_config)
    # Maturin's --config applies to compilation, not its initial cargo metadata.
    env["CARGO_HOME"] = str(cargo_home)
    wheels = venv / "build/wheels" / versions["dynamo"]["commit"]
    command = [venv / "bin/maturin", "build", "--release", "--locked", "--compatibility", "linux",
               "--interpreter", python, "--out", wheels]
    run(command, cwd=dynamo / "lib/bindings/python", env=env, dry_run=dry)
    built = list(wheels.glob("ai_dynamo_runtime-*.whl")) if not dry else [wheels / "ai_dynamo_runtime-*.whl"]
    if len(built) != 1:
        raise RuntimeError(f"Expected one Dynamo runtime wheel, found {built}")
    run([uv, "pip", "install", "--python", python, "--no-deps", "--reinstall", built[0]], env=env, dry_run=dry)
    run([uv, "pip", "install", "--python", python, "--no-deps", "--no-build-isolation",
         "--reinstall", "-e", dynamo, ROOT], env=env, dry_run=dry)
    run([uv, "pip", "check", "--python", python], env=env, dry_run=dry)
    run([python, "-c", ("import ctypes, torch, sglang, nixl, dynamo._core; "
         "from importlib.metadata import entry_points; "
         "import sgl_kernel.flash_attn; "
         "from nebula.integrations.sglang.attention.selected_prefix import load_bitmap_tail, load_rowcut; "
         "assert callable(load_rowcut()) and callable(load_bitmap_tail()); "
         "assert torch.version.cuda.startswith('13.0'); "
         "assert hasattr(dynamo._core, 'EventPublisher'); "
         "entry_points(group='sglang.srt.plugins')['nebula'].load(); "
         "assert 'pic_dynamic_sched' in entry_points(group='dynamo.router_modes')['nebula'].load()(); "
         "ctypes.CDLL('libnixl_capi.so'); print('Nebula runtime imports and native libraries OK')")], env=env, dry_run=dry)
    activation = venv / "bin/activate-nebula"
    if not dry:
        activation.write_text(f". {shlex.quote(str(venv / 'bin/activate'))}\n"
                              f"export CUDA_HOME={shlex.quote(cuda_home)}\n"
                              'export PATH="$CUDA_HOME/bin:$PATH"\n'
                              f"export LD_LIBRARY_PATH={shlex.quote(paths['LD_LIBRARY_PATH'])}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n"
                              f"export NIXL_PLUGIN_DIR={shlex.quote(paths['NIXL_PLUGIN_DIR'])}\n")
    print(f"\nActivate Nebula: source {shlex.quote(str(activation))}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
