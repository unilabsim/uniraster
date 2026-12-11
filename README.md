# UniRaster

**SplitSpace batch camera renderer for [UniSim](https://github.com/unilabsim/unisim) — precompiled for NVIDIA CUDA and Apple Metal, with zero graphics pipeline.**

[PyPI](https://pypi.org/project/uniraster/) · [Documentation](docs/README.md) · [Quickstart](docs/quickstart.md) · [Installation](docs/installation.md) · [简体中文](README_zh.md)

[![PyPI version](https://img.shields.io/pypi/v/uniraster?color=blue)](https://pypi.org/project/uniraster/)
[![CI status](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg)](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/uniraster)](https://pypi.org/project/uniraster/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

UniRaster implements UniSim's `BatchRenderer` contract: given one canonical visual scene and batched body poses, it produces `(num_envs, num_cameras, height, width, 4)` FP16 RGB-D tensors entirely on device. Static geometry is baked once into a shared Scene Capsule, and dynamic robots, objects, and agents are rasterized on top in pure CUDA or Metal compute kernels — no Vulkan, OpenGL, EGL, display server, or hardware RT cores.

## Why UniRaster

| | Traditional RTX / graphics cameras | UniRaster |
| :--- | :--- | :--- |
| **Graphics stack** | Vulkan / OpenGL / EGL context + RT cores | None — pure CUDA C++ or Metal compute |
| **Datacenter GPUs** | Requires RT-capable or virtualized graphics | Native on A100, A800, H100, H800, L40S |
| **Scene sharing** | Per-environment scene copies | One read-only Scene Capsule shared by all envs |
| **Setup on PyPI** | System graphics drivers & SDKs | Prebuilt Linux CUDA & macOS universal2 wheels |
| **Simulator boundary** | Simulator-private scene/model objects | Detached UniSim `RenderSceneDescription` only |

## Supported platforms & prebuilt wheels

| Platform | Backend | PyPI wheel | What you need |
| :--- | :--- | :--- | :--- |
| Linux `x86_64` | CUDA (`sm_80`–`sm_120` + PTX) | `py3-none-manylinux_2_28_x86_64` | NVIDIA driver + CUDA PyTorch; **no `nvcc` needed** |
| macOS (Apple Silicon & Intel) | Metal | `py3-none-macosx_11_0_universal2` | macOS 11.0+; shaders compile via Metal at runtime |
| Other platforms (e.g. Windows, ARM Linux) | CUDA / Metal JIT | `py3-none-any` + sdist | Bundled native sources compile on first GPU launch |

## Installation

Requires Python `3.11+`:

```bash
uv pip install uniraster
```

Verify the installation and run a quick GPU benchmark (on macOS pass `--device metal`):

```bash
uniraster info
uniraster smoke-test --num-envs 1024
```

## Quick start

A UniSim backend supplies the visual scene and camera descriptions. Binding cameras builds the shared Scene Capsule once; the render loop stays on the GPU.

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

renderer.materialize(scene)                   # cold path
renderer.bind_pose_layout(scene.body_names)  # cold path
renderer.bind_cameras(cameras)                # cold path: bakes the Scene Capsule
renderer.update_pose_tensor(
    PoseTensorView(scene.body_names, body_pos_w, body_quat_w)
)
result = renderer.render_tensor(env_origins=env_origins)
rgbd = result.rgbd  # [64, 1, 128, 128, 4], FP16 on CUDA
```

- **Channels:** RGB in `[0, 1]`; channel 3 is metric z-depth in metres.
- **Buffer ownership:** `result.rgbd` is reused on the next call with the same row count — copy it if you need to retain frames across calls.
- **Hot path:** poses, environment origins, row selection, and outputs stay on GPU. NumPy pose updates and host readback are intentionally unsupported.
- **Direct entry point:** if your UniSim version does not yet list `uniraster` in `BATCH_RENDERER_SPECS`, instantiate `uniraster.create_batch_renderer(...)` directly with the same arguments.

## Architecture at a glance

1. **Cold-path bake** — `bind_cameras` triangulates static scene geometry and bakes a read-only Scene Capsule (spherical RGB + metric radial depth probes).
2. **Device pose sync** — `update_pose_tensor` aliases caller-owned `(pos_w, quat_w)` tensors without host copies.
3. **Fused SplitSpace pass** — CUDA / Metal kernels composite dynamic articulated links against the capsule background with exact 1/z depth testing and optional 3D mutual occlusion across agents.

## Scope & limitations

UniRaster follows UniSim's single-canonical-scene contract and fails closed on unsupported features:

- Per-environment scene variants, visual domain randomization, transparency, and camera self-occlusion filters are not supported.
- All cameras bound at one time must share the same vertical FOV.
- The UniSim adapter targets CUDA only; CUDA Graph capture is not declared.
- Static backgrounds use light-field approximation; dynamic geometry is depth-tested against them.
- Tensor `env_ids` renders the full batch before selecting rows. Duplicate or out-of-range IDs are validated on GPU and reported at the `close()` cold boundary.

## Documentation & examples

| Guide | Contents |
| :--- | :--- |
| [Installation](docs/installation.md) | Hardware matrix, CMake AOT builds, environment variables, troubleshooting |
| [Quickstart](docs/quickstart.md) | End-to-end UniSim integration |
| [Adapters](docs/adapters.md) | Simulator adapters and standalone sensors |
| [Scene Capsules](docs/scene_capsules.md) | Capsule format, baking, and probing |
| [SpatialWorld-Bench](docs/spatialworld_bench.md) | Benchmark protocol |
| [Architecture](docs/architecture.md) | SplitSpace kernels and memory layout |
| [Examples](scripts/examples/README.md) | Runnable scripts and MuJoCo / Metal demos |
| [Releasing](docs/releasing.md) | Tag-driven CI, prebuilt wheel pipeline, PyPI Trusted Publishing |

## Development

Clone with the pinned UniSim contract submodule:

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

If cloned without submodules, run `git submodule update --init --recursive` first.

```bash
uv run --frozen pytest
uv run --frozen ruff check .
uv build
uv run --frozen twine check dist/*
```

Tests cover scene conversion, primitive triangulation, factory dispatch, fixed and body-mounted cameras, persistent tensor outputs, host-transfer audits, and `unisim.assert_batch_renderer_conformance`. CUDA tests skip without a CUDA device; Metal integration tests run on macOS. Bug reports and adapter contributions are welcome on [GitHub Issues](https://github.com/unilabsim/uniraster/issues).

## Acknowledgments & citation

UniRaster's SplitSpace operator, Scene Capsule format, and native CUDA/Metal kernels are derived from [SpatialRT](https://github.com/xkqin/SpatialRT) ([spatialrt.com](https://spatialrt.com)), adapted to the UniSim `BatchRenderer` plugin contract. Original Apache-2.0 copyright notices are preserved in source files.

If you use the underlying SplitSpace research, please cite the SpatialRT paper:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## License

[Apache License 2.0](LICENSE)
