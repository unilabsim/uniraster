<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/uniraster-logo-dark.svg">
    <img alt="UniRaster" src="docs/assets/logos/uniraster-logo-light.svg" width="45%">
  </picture>
</p>

<p align="center"><b>Out-of-the-box SplitSpace batch RGB-D rendering for UniSim — CUDA &amp; Metal, without a graphics pipeline</b></p>

<p align="center">
  <a href="https://pypi.org/project/uniraster/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/uniraster?color=blue"></a>
  <a href="https://github.com/unilabsim/uniraster/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/uniraster/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/uniraster"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-yellow.svg"></a>
</p>

<p align="center">
  📦&nbsp;<a href="https://pypi.org/project/uniraster/">PyPI</a> &nbsp;·&nbsp;
  📚&nbsp;<a href="docs/README.md">Documentation</a> &nbsp;·&nbsp;
  🚀&nbsp;<a href="docs/quickstart.md">Quickstart</a> &nbsp;·&nbsp;
  🛠️&nbsp;<a href="docs/installation.md">Installation</a> &nbsp;·&nbsp;
  🏗️&nbsp;<a href="docs/architecture.md">Architecture</a> &nbsp;·&nbsp;
  🌏&nbsp;<a href="README_zh.md">简体中文</a>
</p>

## 💡 Overview

UniRaster turns one canonical visual scene and batched body poses into multi-environment, multi-camera RGB-D for [UniSim](https://github.com/unilabsim/unisim), on one GPU, without Vulkan, OpenGL, EGL, or hardware RT cores.

Physics backends already step thousands of worlds on GPU; the cameras are what hold training back. UniRaster implements UniSim's `BatchRenderer` contract with SpatialRT's **SplitSpace** operator: the static world is baked once into a read-only Scene Capsule shared by every environment, and dynamic robots, objects, and other agents are composited on top in the same native CUDA or Metal kernels.

## ✨ Highlights

- 🚀 **Out of the box on PyPI.** Precompiled wheels for Linux x86_64 (NVIDIA `sm_80`–`sm_120`, statically linked CUDA 12.8 runtime, no `nvcc` required) and macOS (`universal2` Metal backend) work immediately after `pip install`. Other platforms compile the bundled native sources on first GPU launch.
- ⚙️ **Zero graphics pipeline.** Pure CUDA C++ (`sm_80+`) and native Metal compute — no graphics driver, display server, or RT cores needed on datacenter GPUs (A100, A800, H100, H800, L40S) or RTX cards.
- 🌍 **One Scene Capsule, every world.** Static geometry is baked once and shared across all environments; dynamic links are rasterized with depth testing against that background in a single batch.
- ⚡ **Device-only UniSim lifecycle.** Persistent `(num_envs, num_cameras, height, width, 4)` FP16 RGB-D views on the caller's current stream, preallocated pose scratch, and no host readback on the render hot path.
- 🤖 **Primitives & multi-camera views.** Planes, spheres, boxes, cylinders, capsules, ellipsoids, and triangle meshes, with multiple geoms per body, fixed or body-mounted OpenGL cameras, and multi-agent mutual visibility.
- 🧭 **Spatial tools included.** Scene Capsule bakers, exact-EDT 3D-ESDF clearance, and `WorldMutator` for deterministic scene edits and rollback.

## 📦 Installation

Requires Python `3.11+` and a CUDA-capable PyTorch installation for the CUDA backend:

```bash
uv pip install uniraster
```

Verify the installation and run a quick GPU benchmark (on macOS use `--device metal`):

```bash
uniraster info
uniraster smoke-test --num-envs 1024
```

For development, clone with the pinned UniSim contract submodule:

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

If the repository was cloned without submodules, run `git submodule update --init --recursive` before `uv sync`.

## 🚀 Quick start

A UniSim backend supplies the detached visual scene and camera descriptions. The renderer never needs a simulator-private model or data object.

```python
from unisim import PoseTensorView, create_batch_renderer

renderer = create_batch_renderer(
    "uniraster",
    num_envs=64,
    num_cameras=1,
    width=128,
    height=128,
    device="cuda:0",
)
scene = backend.get_render_scene_description()
cameras = backend.get_render_cameras(("front",), width=128, height=128)

renderer.materialize(scene)                  # cold path
renderer.bind_pose_layout(scene.body_names) # cold path
renderer.bind_cameras(cameras)               # cold path: builds the capsule
renderer.update_pose_tensor(
    PoseTensorView(scene.body_names, body_pos_w, body_quat_w)
)
result = renderer.render_tensor(env_origins=env_origins)
rgbd = result.rgbd  # [64, 1, 128, 128, 4], FP16 on CUDA
```

The RGB channels are in `[0, 1]`; the last channel is z-depth in metres. The renderer owns `result.rgbd` and reuses it on the next call with the same row count. Copy it if the consumer must retain the image across calls. NumPy pose updates and host image readback are intentionally unsupported; poses, environment origins, row selection, and outputs stay on the GPU throughout the render hot path.

The factory form requires a UniSim version whose `BATCH_RENDERER_SPECS` marks `uniraster` as available. The direct entry point is always available from this package:

```python
import uniraster

renderer = uniraster.create_batch_renderer(
    num_envs=64, num_cameras=1, width=128, height=128, device="cuda:0"
)
```

## 🧩 Current boundaries

UniRaster follows UniSim's single-canonical-scene contract and fails closed on unsupported features. In this release:

- Per-environment scene variants, visual domain randomization, transparency, and camera self-occlusion filters are not supported.
- Every camera bound at one time must use the same vertical FOV.
- The UniSim adapter supports CUDA only; CUDA Graph capture is not declared.
- Static backgrounds use light-field approximation. Dynamic geometry is rasterized with depth testing against that background.
- Tensor `env_ids` selection renders the full batch before selecting rows; it does not reduce kernel work for small selections. Duplicate and out-of-range IDs are validated on the GPU and reported at the `close()` cold boundary.

## 📚 Documentation

- 🛠️ [Installation guide](docs/installation.md)
- 🚀 [Quickstart](docs/quickstart.md)
- 🧩 [Simulator adapters](docs/adapters.md)
- 🧊 [Scene Capsules](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [Architecture](docs/architecture.md)
- 📦 [Releasing](docs/releasing.md)
- 🧪 [Examples](scripts/examples/README.md)

## 🤝 Development & contributing

```bash
uv sync --frozen
uv run --frozen pytest
uv run --frozen ruff check .
uv build
uv run --frozen twine check dist/*
```

The test suite covers scene conversion, primitive triangulation, plugin factory dispatch, fixed and body-mounted OpenGL cameras, persistent tensor outputs, host-transfer and synchronization audits, and the official `unisim.assert_batch_renderer_conformance` device-only lifecycle check. CUDA tests skip on machines without a CUDA device; Metal integration tests run on macOS.

Questions, bug reports, and new backend or adapter contributions are welcome on [GitHub Issues](https://github.com/unilabsim/uniraster/issues).

## 🔗 Relationship to SpatialRT & citation

UniRaster is derived from [SpatialRT](https://github.com/xkqin/SpatialRT), including its SplitSpace operator, Scene Capsule implementation, native CUDA/Metal sources, and associated tools. This repository intentionally does **not** carry over SpatialRT's Git history, and original copyright notices are retained in the source files.

If you use the underlying SplitSpace research, please cite the original SpatialRT paper:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ License

[Apache License 2.0](LICENSE). SpatialRT's project website is [spatialrt.com](https://spatialrt.com).
