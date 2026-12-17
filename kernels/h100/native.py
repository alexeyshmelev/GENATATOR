"""Build the shared CUDA kernels from checked-in CUDA source in an external cache."""

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import torch


@cache
def library(filename):
    root = Path(__file__).resolve().parent
    source = (root / filename).resolve()
    if source.parent != root or source.suffix != ".cu":
        raise ValueError("Expected a bundled .cu file")
    home = Path(os.environ.get("CUDA_HOME", sys.prefix))
    compiler = home / "bin/nvcc"
    if not compiler.is_file():
        compiler = Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    toolkit = compiler.parent.parent
    runtime = Path(torch.__file__).resolve().parent.parent / "nvidia/cuda_runtime"
    locations = (runtime / "lib", toolkit / "lib64", toolkit / "lib")
    cudart = next((p / "libcudart.so.12" for p in locations if (p / "libcudart.so.12").is_file()), None)
    if cudart is None:
        raise OSError("GENATATOR kernels require the CUDA 12 runtime and nvcc")
    arch = "sm_80" if torch.cuda.get_device_capability() == (8, 0) else "sm_90"
    args = [
        str(compiler),
        "-std=c++17",
        "-O3",
        "--fmad=false",
        f"-arch={arch}",
        "-shared",
        "-Xcompiler=-fPIC",
        "--cudart=none",
        "--cudadevrt=none",
        f"-I{runtime / 'include'}",
        f"-I{toolkit / 'include'}",
        f"-I{root.parent / 'model/vendor/libcudacxx12_1/include'}",
        str(source),
        f"-Xlinker={cudart}",
        "-Xlinker=-rpath",
        f"-Xlinker={cudart.parent}",
    ]
    version = subprocess.check_output([str(compiler), "--version"])
    key = hashlib.sha256(source.read_bytes() + version + repr(args).encode()).hexdigest()
    directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "genatator" / arch / key
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = directory / (source.stem + ".so")
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                built = Path(tmp) / target.name
                subprocess.run([*args, "-o", str(built)], check=True)
                built.replace(target)
    return ctypes.CDLL(str(target))
