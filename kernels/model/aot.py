"""Build the opt-in A100 CUDA leaves from source when first needed."""

from functools import lru_cache
import fcntl
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

MODEL_ROOT = Path(__file__).resolve().parent
RUNTIME_LIBRARIES = {
    "libcudart.so.12": "cuda_runtime",
    "libcublas.so.12": "cublas",
    "libcublasLt.so.12": "cublas",
}
logger = logging.getLogger(__name__)


def _toolkit():
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    candidates = [Path(cuda_home) / "bin/nvcc"] if cuda_home else []
    if nvcc := shutil.which("nvcc"):
        candidates.append(Path(nvcc))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise OSError("Building GENATATOR CUDA leaves requires nvcc from CUDA 12.1. Set CUDA_HOME or add nvcc to PATH.")


def _runtime_library(name, toolkit_root, site_root):
    candidates = (
        site_root / "nvidia" / RUNTIME_LIBRARIES[name] / "lib" / name,
        toolkit_root / "lib64" / name,
        toolkit_root / "lib" / name,
        toolkit_root / "targets/x86_64-linux/lib" / name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise OSError(f"Cannot find {name} in the PyTorch environment or CUDA toolkit.")


@lru_cache(maxsize=None)
def aot_library(source, library_name, *, cublas=False, cxx=17):
    """Return a locally built shared library for a readable CUDA source file."""
    source = MODEL_ROOT / source
    nvcc = _toolkit()
    version = subprocess.run([str(nvcc), "--version"], check=True, capture_output=True).stdout
    if b"release 12.1," not in version:
        raise OSError("Use nvcc from CUDA 12.1 for the qualified GENATATOR A100 leaves.")
    toolkit_root = nvcc.parent.parent
    torch_root = Path(torch.__file__).resolve().parent
    site_root = torch_root.parent
    vendor_headers = MODEL_ROOT / "vendor/libcudacxx12_1/include"
    includes = [
        torch_root / "include", vendor_headers, toolkit_root / "include",
        site_root / "nvidia/cuda_runtime/include", site_root / "nvidia/cublas/include",
    ]
    names = tuple(RUNTIME_LIBRARIES) if cublas else ("libcudart.so.12",)
    libraries = [_runtime_library(name, toolkit_root, site_root) for name in names]
    arguments = [
        str(nvcc), f"-std=c++{cxx}", "-O3", "-shared", "-Xcompiler=-fPIC",
        "-gencode", "arch=compute_80,code=sm_80", "--cudart", "none", "--cudadevrt", "none",
    ]
    arguments.extend(f"-I{path}" for path in includes if path.is_dir())
    arguments.append(str(source))
    for library in libraries:
        arguments.extend((f"-Xlinker={library}", "-Xlinker=-rpath", f"-Xlinker={library.parent}"))
    key = hashlib.sha256(source.read_bytes() + version)
    key.update(repr((arguments, torch.__version__)).encode())
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = cache_home / "genatator" / "a100" / key.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / library_name
    if not target.is_file():
        with (cache / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                logger.info("Building A100 CUDA leaf %s", source.name)
                with tempfile.TemporaryDirectory(dir=cache) as temporary:
                    output = Path(temporary) / library_name
                    try:
                        subprocess.run([*arguments, "-o", str(output)], check=True)
                    except (OSError, subprocess.CalledProcessError) as error:
                        raise OSError(f"Failed to build the A100 CUDA leaf from {source}: {error}") from error
                    output.replace(target)
    return target
