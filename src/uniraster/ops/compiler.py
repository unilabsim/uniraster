# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Zero-configuration multi-architecture CUDA and HIP shared-library loader and JIT compiler."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PKG_DIR = Path(__file__).resolve().parents[1]
NATIVE_DIR = PKG_DIR / "_csrc"
BIN_DIR = PKG_DIR / "_bin"


def get_metal_source_dir() -> Path:
    """Return the packaged Metal host and shader source directory."""
    if (NATIVE_DIR / "splitspace_metal.mm").exists():
        return NATIVE_DIR
    raise FileNotFoundError(f"Could not locate packaged Metal sources in {NATIVE_DIR}")


def get_cuda_source_path() -> Path:
    """Return the packaged CUDA kernel source path."""
    source = NATIVE_DIR / "splitspace_kernels.cu"
    if source.exists():
        return source
    raise FileNotFoundError(f"Could not locate packaged CUDA kernel source {source}")


def find_nvcc() -> str | None:
    """Finds `nvcc` across PATH, CUDA_HOME, CUDA_PATH, and standard Linux/Windows CUDA toolkits."""
    cand = shutil.which("nvcc")
    if cand:
        return cand
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    exe_name = "nvcc.exe" if platform.system().lower() == "windows" else "nvcc"
    search_paths: list[Path] = []
    if cuda_home:
        search_paths.append(Path(cuda_home) / "bin" / exe_name)
    search_paths.extend(
        [
            Path("/usr/local/cuda/bin/nvcc"),
            Path("/usr/local/cuda-12.8/bin/nvcc"),
            Path("/usr/local/cuda-12.6/bin/nvcc"),
            Path("/usr/local/cuda-12.4/bin/nvcc"),
            Path("/usr/local/cuda-12.2/bin/nvcc"),
            Path("/usr/local/cuda-12.1/bin/nvcc"),
            Path("/usr/local/cuda-11.8/bin/nvcc"),
        ]
    )
    for p in search_paths:
        if p.exists():
            return str(p)
    return None


def _stage_local_tmp(so_file: Path, tag: str) -> Path:
    """Stages compiled shared library into node-local temp/shm to prevent NFS dlopen lock contention."""
    tmp_d = Path(tempfile.gettempdir())
    ext = so_file.suffix
    if tmp_d.exists() and os.access(tmp_d, os.W_OK):
        so_hash = hashlib.md5(
            so_file.read_bytes()[:65536] + str(so_file.stat().st_size).encode()
        ).hexdigest()[:8]
        dst = tmp_d / f"libuniraster_cuda_{tag}_{so_hash}_{os.getpid()}{ext}"
        if not dst.exists():
            shutil.copy2(so_file, dst)
        return dst
    return so_file


def find_hipcc() -> str | None:
    root = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or "/opt/rocm"
    return shutil.which("hipcc") or shutil.which(str(Path(root) / "bin" / "hipcc"))


def _build_hip_lib(arch: str, hip_version: str, force: bool) -> Path:
    """Compile the HIP SplitSpace kernels for a ROCm PyTorch device."""
    source = NATIVE_DIR / "splitspace_kernels.hip"
    header = NATIVE_DIR / "splitspace_hip.h"
    flags = ["-x", "hip", "-std=c++17", "-O3", "-shared", "-fPIC", f"--offload-arch={arch}"]
    key = hashlib.sha256(source.read_bytes() + header.read_bytes() + repr((flags, hip_version)).encode())
    cache = Path(os.environ.get("UNIRASTER_CACHE_DIR", Path.home() / ".cache" / "uniraster"))
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"libuniraster_hip_{arch}_{key.hexdigest()[:16]}.so"
    if force or not lib.exists():
        compiler = find_hipcc()
        if not compiler:
            raise RuntimeError("ROCm SplitSpace requires hipcc on PATH or under ROCM_PATH/bin")
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / lib.name
            subprocess.run([compiler, *flags, str(source), "-o", str(output)], check=True)
            output.replace(lib)
    return lib


def ensure_uniraster_cuda_lib(device: str | Any = "cuda:0", force_recompile: bool = False) -> Path:
    """Select HIP or CUDA using the PyTorch build. Both use torch.cuda and the same C ABI."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU available. Install PyTorch with ROCm for AMD or CUDA for NVIDIA "
            "(Ampere sm_80+, Ada sm_89, Hopper sm_90, or newer)."
        )

    dev = torch.device(device)
    if torch.version.hip:
        props = torch.cuda.get_device_properties(dev)
        arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
        if not arch.startswith("gfx"):
            raise RuntimeError(f"Cannot determine ROCm GPU architecture for {dev}")
        return _build_hip_lib(arch, torch.version.hip, force_recompile)
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"sm_{major}{minor}"
    arch_compact = f"sm{major}{minor}"
    cu_src = get_cuda_source_path()
    h_src = cu_src.with_name("splitspace_kernels.h")
    hash_payload = cu_src.read_bytes() + (h_src.read_bytes() if h_src.exists() else b"")
    src_hash = hashlib.sha256(hash_payload).hexdigest()[:12]

    is_windows = platform.system().lower() == "windows"
    ext = ".dll" if is_windows else ".so"

    # 1. Check ahead-of-time CMake prebuilt binary inside `uniraster/_bin/`
    for prebuilt_name in (
        f"libuniraster_cuda_{arch_compact}{ext}",
        f"libuniraster_cuda{ext}",
        f"uniraster_cuda{ext}",
    ):
        cand = BIN_DIR / prebuilt_name
        if cand.exists() and not force_recompile:
            return _stage_local_tmp(cand, f"prebuilt_{arch_compact}")

    # 2. Check cached nvcc build inside `$UNIRASTER_CACHE_DIR`
    default_cache = Path(tempfile.gettempdir()) / "uniraster_cuda_cache"
    cache_dir = Path(os.environ.get("UNIRASTER_CACHE_DIR", default_cache))
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_lib = cache_dir / f"libuniraster_cuda_{arch}_{src_hash}{ext}"

    if out_lib.exists() and not force_recompile:
        return _stage_local_tmp(out_lib, f"{arch}_{src_hash}")

    nvcc = find_nvcc()
    if nvcc is None:
        raise RuntimeError(
            f"Could not find `nvcc` to compile UniRaster SplitSpace kernels for {arch}, "
            f"and no prebuilt binary was found in {BIN_DIR}. "
            f"Either install the CUDA Toolkit (`CUDA_HOME`), or pre-build via CMake (`cmake -B build && cmake --build build`)."
        )

    tmp_lib = out_lib.with_name(f"{out_lib.stem}.tmp.{os.getpid()}{ext}")
    cmd = [
        nvcc,
        "-O3",
        f"-arch={arch}",
        "--use_fast_math",
        "--shared",
        "-DUNIRASTER_EXPORTS=1",
        f"-I{cu_src.parent}",
    ]
    if is_windows and shutil.which("cl") is None:
        import glob

        cl_matches = sorted(
            glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe")
        )
        if cl_matches:
            cmd.extend(["-ccbin", str(Path(cl_matches[-1]).parent)])
    if not is_windows:
        cmd.extend(["-cudart", "static", "-Xcompiler", "-fPIC"])
    cmd.extend([str(cu_src), "-o", str(tmp_lib)])
    subprocess.run(cmd, check=True)
    tmp_lib.replace(out_lib)
    return _stage_local_tmp(out_lib, f"{arch}_{src_hash}")


def ensure_uniraster_metal_lib(force_recompile: bool = False) -> Path:
    """Builds and returns the native Metal backend; shaders compile through Metal.framework at runtime."""
    if platform.system() != "Darwin":
        raise RuntimeError("The UniRaster Metal backend is available only on macOS.")
    source_dir = get_metal_source_dir()
    host_src = source_dir / "splitspace_metal.mm"
    shader_src = source_dir / "splitspace_kernels.metal"
    header_src = source_dir / "splitspace_metal.h"
    src_hash = hashlib.sha256(
        host_src.read_bytes() + shader_src.read_bytes() + header_src.read_bytes()
    ).hexdigest()[:12]

    prebuilt = BIN_DIR / "libuniraster_metal.dylib"
    if prebuilt.exists() and not force_recompile:
        return prebuilt
    build_dir = Path(os.environ.get("UNIRASTER_METAL_BUILD_DIR", PKG_DIR / "build" / "metal"))
    build_dir.mkdir(parents=True, exist_ok=True)
    out_lib = build_dir / f"libuniraster_metal_{src_hash}.dylib"
    if out_lib.exists() and not force_recompile:
        return out_lib

    compiler = shutil.which("clang++")
    if compiler is None:
        raise RuntimeError(
            "Could not find clang++. Install Xcode Command Line Tools to build the Metal backend."
        )
    tmp_lib = out_lib.with_name(f"{out_lib.stem}.tmp.{os.getpid()}.dylib")
    cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fobjc-arc",
        "-fPIC",
        "-shared",
        "-DUNIRASTER_EXPORTS=1",
        str(host_src),
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        str(tmp_lib),
    ]
    subprocess.run(cmd, check=True)
    tmp_lib.replace(out_lib)
    return out_lib


def get_runtime_diagnostics() -> dict[str, Any]:
    """Collects environment, CUDA toolkit, and GPU architecture diagnostics for `uniraster info`."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_source": None,
        "hip_source": str(NATIVE_DIR / "splitspace_kernels.hip"),
        "hipcc_path": find_hipcc(),
        "nvcc_path": find_nvcc(),
        "torch_available": False,
        "cuda_available": False,
        "gpus": [],
        "metal_supported": platform.system() == "Darwin",
        "metal_source": None,
    }
    try:
        info["cuda_source"] = str(get_cuda_source_path())
    except FileNotFoundError:
        pass
    if platform.system() == "Darwin":
        try:
            info["metal_source"] = str(get_metal_source_dir() / "splitspace_kernels.metal")
        except FileNotFoundError:
            info["metal_supported"] = False
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        info["torch_hip_version"] = torch.version.hip
        info["torch_cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            for idx in range(torch.cuda.device_count()):
                cap = torch.cuda.get_device_capability(idx)
                props = torch.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        **(
                            {"gfx": getattr(props, "gcnArchName", None)}
                            if torch.version.hip
                            else {"sm": f"sm_{cap[0]}{cap[1]}"}
                        ),
                        "vram_gib": round(props.total_memory / (1024**3), 2),
                    }
                )
    except ImportError:
        pass
    return info
