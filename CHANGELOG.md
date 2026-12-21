# Changelog

## Unreleased

- **License:** relicensed from Apache-2.0 to MITNC-1.0 (MIT + NO CLAUDE; SPDX `LicenseRef-MITNC-1.0`). The per-file SPDX headers now carry `LicenseRef-MITNC-1.0`; copyright ownership is unchanged.

## 0.3.4 - 2026-12-21

- **Performance:** optimized SplitSpace CUDA triangle coverage, early occlusion rejection, shared-memory triangle batching, and single-probe software sampling. RTX 4090 benchmarks show 12.7%–42.9% higher dense-scene throughput and 14.1% higher single-probe software-fallback throughput, with bit-identical FP16 RGB-D output across the comparison matrix.
- **Fixed:** SplitSpace CUDA tiles that exceed the 4096-triangle list capacity now rasterize the complete triangle set instead of dropping arbitrary surfaces. Normal tiles keep the bounded-list fast path; overflow affects only the tiles that need it, restoring correct nearest-surface depth for dense articulated meshes.

## 0.3.3 - 2026-12-18

- **Dependency:** relaxed `unisim-core` from `~=2.11.0` to `>=2.11.0,<3.0.0` so UniLab can adopt unisim-core 2.12.x (tactile contract) without a UniRaster release per minor; the batch-render contract the package declares (`UNISIM_PERCEPTION_CONTRACT_VERSION`) is unchanged in 2.12.0.

## 0.3.2 - 2026-12-15

- **Fixed:** SplitSpace CUDA v4 `SharedTriV4` rasterization anchored barycentric edge functions to the global origin, causing FP32 cancellation on large world offsets and leaking back-face or background pixels along shared edges near sphere poles (issue #13). Edge equations are now anchored to vertex C with explicit FP32 arithmetic, keeping dynamic geometry watertight for both fixed and mounted 6-DoF cameras; adds regression coverage across resolutions `8×8`–`128×128`.

## 0.3.1 - 2026-12-15

- **SplitSpace CUDA v4 performance:** hardware seamless `RGBA16F` layered cubemap TMU sampling, single-launch GPU batch-state preparation, L2-cache-aware dynamic `uint16_t` tile chunking with a 1D flattened grid (removing the `65,535` per-launch ceiling), pre-normalized `SharedTriV4` triangle setup, `<HAS_TABLETOP>` specialization, and `__stcs`/`__ldg` streaming stores. On RTX 4090 (`128×128`) the official OptiX comparison reaches up to `4.33M FPS` (`3.66×–5.40×` OptiX, `6.10×–6.65×` `0.3.0` SplitSpace) while cutting process VRAM by `4.23×–6.46×`; verified on RTX 6000D (`sm_120`).
- **Fixed-camera fast path:** when every bound camera has `mount_body=None`, bake a native `1:1` `[C, H, W, 4]` FP16 static background on the cold path (`bake_fixed_views_from_mesh_gpu`) and composite dynamic triangles over it on the hot path; mounted 6-DoF cameras automatically use the full 360° cubemap light-field path. Align SplitSpace static/dynamic shading and `fov_y` focal length with the OptiX batch renderer, reducing official-scene RGB MAE from `0.1936` to `0.00137` and depth MAE from `6.25 cm` to `0.028 mm`.
- **Changed:** resolve `unisim-core~=2.11.0` from PyPI and remove the `third_party/unisim` git submodule.

## 0.3.0 - 2026-12-15

- **OptiX batch renderer:** add an optional `backend="optix"` implementation of the UniSim `BatchRenderer` contract, with backend-neutral scene/pose inputs, shared mesh GAS, per-world instance refits, analytic primitives and planes, and persistent FP16 RGB-D Torch output. Add the pinned `optix` extra for Python 3.12+, native conformance coverage, documentation, and a reproducible SpatialRT/OptiX visual and throughput comparison. Verify binary-only OptiX installation in the PyPI release workflow.
- Implemented the UniRaster half of the UniSim perception co-design (unilabsim/unisim#632); see [docs/perception-codesign.md](docs/perception-codesign.md) for the impact assessment. The package's runtime imports are unchanged; its dependency floor is raised with this release (see below).
- Added `uniraster.UNISIM_PERCEPTION_CONTRACT_VERSION` (`1`), the perception contract version the package is built against; the UniSim plugin factory reads it before it constructs a renderer and refuses a plugin built against another version. UniSim now declares the plugin `available`, so `unisim.create_batch_renderer("uniraster", ...)` dispatches to this package.
- Added `tests/test_perception_conformance.py`: UniSim's frozen reference consumer and contract vectors (`assert_perception_stack_conformance`) run with the real CUDA renderer over MuJoCo (`HOST_BRIDGE` packet published to CUDA) and MJWarp (`DEVICE_RESIDENT` aliased pose view), covering the quaternion convention, static and dynamic rows, selected rows, reset, rebuild, device, close, and a fixed camera under non-zero `env_origins`; an engine without a render projection (Motrix) is refused before a renderer is constructed.
- **Fixed:** a fixed camera ignored `env_origins`. The scene moved with its environment origin while the camera stayed at its world offset, so a non-zero origin took the camera out of its scene. A fixed camera now belongs to its environment frame and keeps its offset from the origin, as a mounted camera rides its body. Renders with zero origins are unchanged.
- **Changed (documentation and examples):** the README quick start, `docs/adapters.md`, and `scripts/examples/unisim_mjwarp_render_smoke.py` bind the renderer with `unisim.perception.PerceptionStack`, the reference consumer, instead of assembling a pose view from `get_tracked_body_views()` by hand. `scripts/examples/mujoco_demo.py` stays as the sensor-level bridge for a bare MuJoCo or MJX loop and for Metal on macOS.
- **Dependency:** raised `unisim-core` from `>=2.10.0` to `~=2.11.0`, the release that declares this plugin `available` and publishes the perception co-design contract the package declares (`UNISIM_PERCEPTION_CONTRACT_VERSION`). The `third_party/unisim` submodule is pinned to the UniSim 2.11.0 release commit.

## 0.2.1 - 2026-12-14

- **Visual domain randomization:** port SpatialRT's Visual DR architecture to both native CUDA and Metal backends. Randomize camera mounting and intrinsics, dynamic-link materials, key lighting, and procedural tabletops per episode; apply photometric and RGB-D sensor degradation with per-frame noise, dropout, and quantization.
- **Rendering compatibility:** preserve clean RGB-D alongside randomized observations, support deterministic full or partial resets, and retain bit-exact output through the original native paths when DR is disabled. Add reproducible Metal/CUDA render matrices and native regression coverage.

## 0.2.0 - 2026-12-14

- **Performance:** fuse dynamic-mesh projection, shading, culling, and tile binning on CUDA and Metal for triangle-soup meshes (`V >= 2T`). The fused path writes projected vertices only for visible triangles and avoids a full projected-vertex read pass during binning; shared-vertex meshes retain the separate-kernel path. Rendering output is unchanged.

## 0.1.1 - 2026-12-12

First release on the UniSim 2.10 batch-render contract, part of unilabsim/unisim#614.

- **Breaking:** require `unisim-core>=2.10.0`. The plugin imports the contract from `unisim.perception.batch_render` and `unisim.perception.descriptors` and uses only the tensor lifecycle (`bind_pose_layout`, `update_pose_tensor`, `render_tensor`). 0.1.0 declared `unisim-core>=2.9.4`, which has neither module.
- **Fixed:** a camera whose optical axis is exactly vertical rendered its image rotated about that axis by an angle unrelated to its roll (90 degrees for the identity frame). Overhead cameras now follow the OpenGL image orientation.
- **Added:** `scripts/examples/unisim_mjwarp_render_smoke.py` renders an MJWarp scene through UniSim's public API, checks the frames against the simulated poses, and measures throughput.

Create renderers with `uniraster.create_batch_renderer(...)`. `unisim.create_batch_renderer("uniraster", ...)` fails closed until UniSim marks the plugin `available`.
