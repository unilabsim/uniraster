# UniRaster

[简体中文](README_zh.md)

UniRaster is a SplitSpace-backed batch camera renderer and a plugin for the
[UniSim](https://github.com/unilabsim/unisim) `BatchRenderer` contract. It turns one
canonical visual scene and batched body poses into multi-environment, multi-camera
RGB-D without Vulkan, OpenGL, EGL, or hardware RT cores.

The GitHub repository, PyPI distribution, Python namespace, CLI, and UniSim plugin
identity are all named `uniraster`.

## Features

- Implements the complete device-only UniSim lifecycle: `materialize`, camera and
  pose binding, tensor rendering, cold-path rebuild, and idempotent close.
- Produces fixed-shape `(num_envs, num_cameras, height, width, 4)` RGB-D as
  persistent CUDA FP16 views with no host-readback profile.
- Bakes static geometry into a shared Scene Capsule and composites dynamic body
  meshes with the CUDA SplitSpace operator.
- Supports planes, spheres, boxes, cylinders, capsules, ellipsoids, and triangle
  meshes, including multiple geoms per body.
- Supports fixed and body-mounted cameras using only the OpenGL convention.
- Aliases caller-owned `pos_w` and `quat_w` tensors, uses preallocated pose scratch,
  launches on the caller's current stream, and reuses row-selection output buffers.
- Retains the standalone CUDA and Metal sensors, capsule bakers, ESDF tools, examples,
  and benchmarks inherited from SpatialRT. The UniSim plugin currently targets CUDA.

## Installation

Requires Python `>=3.11`.

```bash
uv pip install uniraster
```

A CUDA-capable PyTorch installation, an NVIDIA `sm_80` or newer GPU, and `nvcc` are
required for the UniSim CUDA plugin. Native sources are included in the wheel and
compiled for the active GPU on first use. See [the installation guide](docs/installation.md)
for ahead-of-time builds and the standalone Metal support.

For development, clone with the pinned UniSim contract submodule:

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

If the repository was cloned without submodules, run
`git submodule update --init --recursive` before `uv sync`.

## Quick start

A UniSim backend supplies the detached visual scene and camera descriptions. The
renderer never needs a simulator-private model or data object.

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

The RGB channels are in `[0, 1]`; the last channel is z-depth in metres. The
renderer owns `result.rgbd` and reuses it on the next call with the same row count.
Copy it if the consumer must retain the image across calls. NumPy pose updates and
host image readback are intentionally unsupported; poses, environment origins, row
selection, and outputs stay on the GPU throughout the render hot path.

The factory form requires a UniSim version whose `BATCH_RENDERER_SPECS` marks
`uniraster` as available. The direct entry point is always available from this
package:

```python
import uniraster

renderer = uniraster.create_batch_renderer(
    num_envs=64, num_cameras=1, width=128, height=128, device="cuda:0"
)
```

## Current boundaries

UniRaster follows UniSim's single-canonical-scene contract and fails closed on
unsupported features. In this release:

- Per-environment scene variants, visual domain randomization, transparency, and
  camera self-occlusion filters are not supported.
- Every camera bound at one time must use the same vertical FOV.
- The UniSim adapter supports CUDA only; CUDA Graph capture is not declared.
- Static backgrounds use light-field approximation. Dynamic geometry is rasterized
  with depth testing against that background.
- Tensor `env_ids` selection renders the full batch before selecting rows; it does
  not reduce kernel work for small selections. Duplicate and out-of-range IDs are
  validated on the GPU and reported at the `close()` cold boundary.

## Development and verification

```bash
uv sync --frozen
uv run --frozen pytest
uv run --frozen ruff check .
uv build
uv run --frozen twine check dist/*
```

The test suite covers scene conversion, primitive triangulation, plugin factory
dispatch, fixed and body-mounted OpenGL cameras, persistent tensor outputs, host-transfer
and synchronization audits, and the official `unisim.assert_batch_renderer_conformance`
device-only lifecycle check. CUDA tests
skip on machines without a CUDA device.

Release instructions and PyPI Trusted Publishing setup are in
[docs/releasing.md](docs/releasing.md).

## Relationship to SpatialRT

UniRaster is derived from [SpatialRT](https://github.com/xkqin/SpatialRT), including
its SplitSpace operator, Scene Capsule implementation, native CUDA/Metal sources,
and associated tools. This is a new repository and intentionally does **not** carry
over SpatialRT's Git history. Original copyright notices are retained in the source
files.

The original work is licensed under **Apache License 2.0**. UniRaster preserves that
license in [LICENSE](LICENSE). SpatialRT's project website is
[spatialrt.com](https://spatialrt.com).

If you use the underlying SplitSpace research, cite the original SpatialRT paper:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
