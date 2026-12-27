"""Build the generated DSP skeleton and its native ARM client."""

import argparse
from pathlib import Path
import shutil
import subprocess

from tilelang.hexagon.runtime import linux_build
from tilelang.hexagon.runtime.elf_crc import add_load_crc
from tilelang.hexagon.runtime.env import HexagonSDK


def build(out):
    arch = (out / "arch").read_text()
    board = arch == "v73"
    project = out / "project"
    iface = (out / "interface").read_text()
    sdk = HexagonSDK(dsp_arch=arch).validate()
    env = dict(sdk.environ, CMAKE_BUILD_PARALLEL_LEVEL="1", MAX_JOBS="1")

    def compile_for(*args):
        subprocess.run([sdk.build_cmake, *args], cwd=project, env=env, check=True)

    compile_for("hexagon", "DSP_ARCH=" + arch, "TL_HEXAGON_LEGACY_COMPUTE_RES=" + ("ON" if board else "OFF"))
    lib = next(project.glob(f"hexagon_*_{arch}/**/lib{iface}_skel.so"))
    staged = out / "stage" / lib.name
    shutil.copy2(lib, staged)
    if board:
        linux_build.validate_dsp_artifact(staged, arch)
        add_load_crc(staged)
        exe = linux_build.build_linux_host(project, iface, sdk, env)
    else:
        compile_for("android")
        exe = next(project.glob(f"android_*_aarch64/**/{iface}_agent"))
    shutil.copy2(exe, out / "stage" / "sd-arm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out.resolve())
