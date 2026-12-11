# Installation Guide

UniRaster is a pure-CUDA embodied visual and physical interaction engine. Unlike traditional graphics simulators (Vulkan, OpenGL/EGL), **UniRaster requires zero graphics drivers, zero X11/Wayland/EGL display servers, and zero hardware RT Cores**. The native sources are packaged in `uniraster/_csrc/` in both source checkouts and wheels.

---

## 1. Supported Hardware & Software Matrix

| Component | Supported Configurations | Notes |
| :--- | :--- | :--- |
| **Datacenter GPUs (Non-RTX)** | NVIDIA **A100**, **A800** (`sm_80`), **H100**, **H800**, **H20** (`sm_90`), **L40S** (`sm_89`) | Primary target; zero RT-Core dependency |
| **Workstation GPUs (RTX)** | NVIDIA **RTX 3090 / A6000** (`sm_86`), **RTX 4090 / 6000 Ada** (`sm_89`), **RTX 5090** (`sm_120`) | Full compatibility on Linux & Windows |
| **Operating System** | Linux (`x86_64` / `aarch64`), Windows 10/11 (`x64`), macOS for Metal |  |
| **Python** | `3.11` and newer | Matches modern PyTorch and UniLab |
| **CUDA Toolkit** | Optional at runtime; CUDA `12.1`+ (`nvcc` in `PATH` or `$CUDA_HOME`) only for JIT fallback or custom builds | Precompiled Linux x86_64 wheels statically link the CUDA 12.8 runtime |
| **PyTorch** | `torch >= 2.1` (CUDA build matching your driver) | Zero-copy tensor pointers passed directly to `SplitSpace` |

---

## 2. Install from PyPI

With [`uv`](https://docs.astral.sh/uv/) installed:

```bash
uv pip install uniraster
```

Inside an existing virtual environment, `python -m pip install uniraster` remains supported. Optional dependencies are available as extras:

```bash
uv pip install "uniraster[mujoco,media]"
```

On Linux x86_64 (NVIDIA `sm_80`–`sm_120`, with PTX forward compatibility) and macOS (`universal2` for Apple Silicon and Intel), PyPI ships precompiled wheels that work out of the box without `nvcc` or Xcode Command Line Tools. On other platforms, or when `force_recompile=True`, UniRaster compiles an architecture-exact binary (`-O3 --use_fast_math -arch=sm_XX`) from the bundled sources on first GPU launch and caches it in `$UNIRASTER_CACHE_DIR`.

Verify your installation and the precompiled (or JIT-compiled) `SplitSpace` library for your active GPU:

```bash
uniraster info
uniraster compile
uniraster smoke-test --num-envs 1024
```

---

## 3. Development Install from Source

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

`uv sync` creates `.venv`, installs the package in editable mode, and installs the default `dev` dependency group. The checked-in `uv.lock` makes this environment reproducible.

```bash
uv sync --extra mujoco --extra media  # optional simulator and media dependencies
uv run pytest
uv run ruff check .
uv run uniraster info
```

For a one-off editable install into an existing environment, use `uv pip install -e .`.

---

## 4. Ahead-of-Time Multi-Arch CMake Build

If your training compute nodes do **not** have `nvcc` mounted at runtime, pre-compile a multi-architecture standalone library (`sm_80;sm_86;sm_89;90`) on a build node:

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90"
cmake --build build -j
cmake --install build --prefix src
uv sync
```

When `uniraster/_bin/libuniraster_cuda.so` (Linux) or `uniraster_cuda.dll` (Windows) is present, `uniraster.ops.compiler` loads it directly and never invokes `nvcc` at runtime. Wheels built after this step include the prebuilt binaries as package data. Package metadata and build configuration are defined entirely in `pyproject.toml`; no `setup.py` or `MANIFEST.in` is required.

---

## 5. Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `UNIRASTER_CACHE_DIR` | `/tmp/uniraster_cuda_cache` | Directory caching JIT-compiled `libuniraster_cuda_<sm>_<hash>.so/.dll` |
| `CUDA_HOME` / `CUDA_PATH` | Auto-detected | Path to CUDA Toolkit root containing `bin/nvcc` |

---

## 6. Troubleshooting

- **`RuntimeError: Could not find nvcc to compile UniRaster SplitSpace kernels`**:
  Export `CUDA_HOME=/usr/local/cuda` (or load your cluster's CUDA module via `module load cuda/12.4`) and re-run `uniraster compile`, or pre-build via CMake on a login node.
- **NFS File-Lock Contention Across Multi-Node Distributed Jobs**:
  `uniraster.ops.compiler` automatically stages compiled `.so`/`.dll` binaries into node-local `/tmp/libuniraster_cuda_*_<pid>.so` before calling `dlopen`, eliminating NFS lock stalls on multi-node distributed runs.
