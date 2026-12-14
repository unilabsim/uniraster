# UniRaster

**SplitSpace batch camera renderer for [UniSim](https://github.com/unilabsim/unisim) — CUDA & Metal, without a graphics pipeline.**

[PyPI](https://pypi.org/project/uniraster/) · [Documentation](docs/README.md) · [Quickstart](docs/quickstart.md) · [Installation](docs/installation.md) · [简体中文](README_zh.md)

[![PyPI version](https://img.shields.io/pypi/v/uniraster?color=blue)](https://pypi.org/project/uniraster/)
[![CI status](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg)](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/uniraster)](https://pypi.org/project/uniraster/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

## 💡 Overview

UniRaster implements UniSim's `BatchRenderer` contract: from one canonical visual scene and batched body poses, it produces multi-environment, multi-camera FP16 RGB-D tensors entirely on GPU. Static geometry is baked once into a shared Scene Capsule, and dynamic robots, objects, and agents are composited on top with pure CUDA or Metal kernels — no Vulkan, OpenGL, EGL, or hardware RT cores.

## ✨ Highlights

- 🚀 **Easy install** — `pip install uniraster` on Python `3.11+` with prebuilt wheels for Linux CUDA (`sm_80`–`sm_120`) and macOS Metal.
- 🖥️ **Multi-platform support** — NVIDIA datacenter and RTX GPUs on Linux, Apple Silicon Macs on macOS, and automatic source compilation fallback on other platforms.
- ⚙️ **Zero graphics pipeline** — runs natively on datacenter GPUs (A100, H100, L40S) and RTX cards without graphics drivers or display servers.
- 🌍 **One scene, every world** — a single read-only Scene Capsule is shared across all environments.
- ⚡ **Device-only hot path** — persistent `(num_envs, num_cameras, H, W, 4)` FP16 RGB-D on the caller's stream, with no host readback.
- 🤖 **Flexible scenes** — planes, spheres, boxes, cylinders, capsules, ellipsoids, and triangle meshes; fixed or body-mounted cameras and multi-agent occlusion.

## 📦 Installation

```bash
uv pip install uniraster

uniraster info
uniraster smoke-test --num-envs 1024   # add --device metal on macOS
```

## 🚀 Quick start

```python
import uniraster
from unisim import PoseTensorView

# Cold path: project the canonical visual scene and its cameras from the backend.
scene = backend.get_render_scene_description()
cameras = backend.get_render_cameras(("front",), width=128, height=128)
renderer = uniraster.create_batch_renderer(
    num_envs=64,
    num_cameras=1,
    width=128,
    height=128,
    device="cuda:0",
)

renderer.materialize(scene)
renderer.bind_pose_layout(scene.body_names)
renderer.bind_cameras(cameras)  # bakes the shared Scene Capsule

# Hot path: bind the simulated body poses and render on the caller's stream.
poses = backend.get_tracked_body_views(scene.body_names)
renderer.update_pose_tensor(PoseTensorView(scene.body_names, poses.pos_w, poses.quat_w))
result = renderer.render_tensor()
rgbd = result.rgbd  # [64, 1, 128, 128, 4]: RGB in [0, 1], channel 3 is z-depth (m)
```

`result.rgbd` is reused on the next call with the same row count; copy it to keep frames across calls. `poses` above are the tracked-body views of an MJWarp backend created with `body_state_required=True`; [`scripts/examples/unisim_mjwarp_render_smoke.py`](scripts/examples/unisim_mjwarp_render_smoke.py) is a complete example. `unisim.create_batch_renderer("uniraster", ...)` dispatches to the same renderer once UniSim marks the plugin `available`.

## 🛠️ Development

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen

uv run --frozen pytest
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy src/uniraster
uv run --frozen pyright
```

## 📚 Documentation

[Quickstart](docs/quickstart.md) · [Installation](docs/installation.md) · [Adapters](docs/adapters.md) · [Scene Capsules](docs/scene_capsules.md) · [Visual DR](docs/visual_dr.md) · [Architecture](docs/architecture.md) · [Examples](scripts/examples/README.md) · [Releasing](docs/releasing.md)

## 🙏 Acknowledgments & citation

UniRaster's SplitSpace operator and native CUDA/Metal kernels are derived from [SpatialRT](https://github.com/xkqin/SpatialRT) ([spatialrt.com](https://spatialrt.com)), adapted to the UniSim `BatchRenderer` contract. If you use the underlying SplitSpace research, please cite:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ License

[Apache License 2.0](LICENSE)
