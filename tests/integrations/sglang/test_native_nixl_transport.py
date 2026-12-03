"""Native adapter contract without a GPU or an installed NIXL runtime."""
import pathlib
import shutil
import subprocess

import pytest


def test_native_transfer_retains_dma_ownership_until_terminal(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler is required for the native transport contract")
    root = pathlib.Path(__file__).resolve().parents[3]
    native = root / "python/nebula/integrations/sglang/transfer/native"
    fixtures = pathlib.Path(__file__).parent / "native"
    library = tmp_path / "libfake_nixl.so"
    executable = tmp_path / "test_nixl_transport"
    subprocess.run(
        [compiler, "-std=c++17", "-shared", "-fPIC", f"-I{native}",
         str(fixtures / "fake_nixl_capi.cpp"), "-o", str(library)],
        check=True, capture_output=True, text=True,
    )
    command = [
        compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
        f"-I{native}", str(fixtures / "test_nixl_transport.cpp"),
        str(native / "nixl_transport.cpp"), "-o", str(executable),
    ]
    if shutil.which("uname") and subprocess.check_output(["uname"], text=True).strip() == "Linux":
        command.append("-ldl")
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(executable), str(library)], check=True, timeout=15,
                   capture_output=True, text=True)
