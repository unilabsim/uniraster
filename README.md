# UniRaster

**SplitSpace batch camera renderer for [UniSim](https://github.com/unilabsim/unisim) — CUDA, ROCm & Metal, without a graphics pipeline.**

[PyPI](https://pypi.org/project/uniraster/) · [Documentation](docs/README.md) · [Quickstart](docs/quickstart.md) · [Installation](docs/installation.md) · [简体中文](README_zh.md)

[![PyPI version](https://img.shields.io/pypi/v/uniraster?color=blue)](https://pypi.org/project/uniraster/)
[![CI status](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg)](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/uniraster)](https://pypi.org/project/uniraster/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

## 💡 Overview

UniRaster implements UniSim's `BatchRenderer` contract: from one canonical visual scene and batched body poses, it produces multi-environment, multi-camera FP16 RGB-D tensors entirely on GPU. Static geometry is baked once into a shared Scene Capsule, and dynamic robots, objects, and agents are composited on top with CUDA, HIP, or Metal kernels — no Vulkan, OpenGL, EGL, or hardware RT cores.

## ✨ Highlights

- 🚀 **Easy install** — `pip install uniraster` on Python `3.11+` with prebuilt wheels for Linux CUDA (`sm_80`–`sm_120`) and macOS Metal.
- 🖥️ **Multi-platform support** — NVIDIA and [AMD ROCm](docs/installation.md#amd-rocm-on-linux) GPUs on Linux, Apple Silicon Macs on macOS, and automatic source compilation fallback on other platforms.
- ⚙️ **Zero graphics pipeline** — runs natively on datacenter GPUs (A100, H100, L40S) and RTX cards without graphics drivers or display servers.
- 🌍 **One scene, every world** — a single read-only Scene Capsule is shared across all environments.
- ⚡ **Device-only hot path** — persistent `(num_envs, num_cameras, H, W, 4)` FP16 RGB-D on the caller's stream, with no host readback.
- 🤖 **Flexible scenes** — planes, spheres, boxes, cylinders, capsules, ellipsoids, and triangle meshes; fixed or body-mounted cameras and multi-agent occlusion.
- **Optional OptiX backend** — ray-traced RGB-D through `warp-optix` on Python 3.12+, using the same backend-neutral scene, pose, camera, and output contract as SplitSpace.

## 📦 Installation

```bash
uv pip install uniraster

uniraster info
uniraster smoke-test --num-envs 1024   # add --device metal on macOS
```

## 🚀 Quick start

Bind the renderer to a UniSim backend's body-pose plane with `PerceptionStack`,
the reference consumer of the perception contracts. The same lines serve
MuJoCo, MJWarp, and any other backend that declares a render projection.

```python
import uniraster
import unisim
from unisim.perception import PerceptionStack

backend = unisim.create_backend("mjwarp", scene, num_envs=64, body_state_required=True)
unisim.require_perception_support(  # fails closed, naming what the backend lacks
    backend.get_perception_capabilities(), "body_pose", "render_scene"
)

# Cold path: the stack projects the visual scene, builds the renderer through
# its factory, and binds the renderer to the backend's body-pose plane.
stack = PerceptionStack(
    backend,
    renderer=lambda scene: unisim.create_batch_renderer(
        "uniraster", num_envs=64, num_cameras=1, width=128, height=128, device="cuda:0"
    ),
    device="cuda:0",
)
(camera,) = backend.get_render_cameras(("front",), width=128, height=128)
stack.renderer.bind_cameras((camera,))  # bakes the shared Scene Capsule

# Hot path: one read of the pose plane feeds every bound plugin, on the caller's stream.
stack.publish()
result = stack.renderer.render_tensor()
rgbd = result.rgbd  # [64, 1, 128, 128, 4]: RGB in [0, 1], channel 3 is z-depth (m)
```

`result.rgbd` is reused on the next call with the same row count; copy it to keep frames across calls. [`scripts/examples/unisim_mjwarp_render_smoke.py`](scripts/examples/unisim_mjwarp_render_smoke.py) is a complete example. `unisim.create_batch_renderer("uniraster", ...)` dispatches to the same renderer, and `uniraster.UNISIM_PERCEPTION_CONTRACT_VERSION` is the UniSim perception contract version this package is built against. A caller that brings its own poses keeps the lower-level lifecycle `materialize` → `bind_pose_layout` → `update_pose_tensor` → `render_tensor`; a fixed camera belongs to its environment frame and follows `env_origins`. The impact assessment of the co-design on this repository is in [docs/perception-codesign.md](docs/perception-codesign.md).

For the OptiX backend, install `uniraster[optix]` on Python 3.12+ with a compatible NVIDIA OptiX driver and pass `backend="optix"` to the same factory. It supports the same geometry and tensor lifecycle, without importing or accessing simulator-private model/data. The backend currently does not support transparency, camera filters, or CUDA graph capture; bounded geometry must remain in its environment cell.

![SpatialRT and OptiX RGB-D comparison](docs/images/optix-splitspace-rgbd.png)

## 🛠️ Development

```bash
git clone https://github.com/unilabsim/uniraster.git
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

UniRaster's SplitSpace operator and native CUDA/HIP/Metal kernels are derived from [SpatialRT](https://github.com/xkqin/SpatialRT) ([spatialrt.com](https://spatialrt.com)), adapted to the UniSim `BatchRenderer` contract. If you use the underlying SplitSpace research, please cite:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ License

[MITNC-1.0](LICENSE) (MIT + NO CLAUDE)
