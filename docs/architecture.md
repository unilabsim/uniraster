# Architecture

UniRaster splits every frame into the part of the world that never moves and the part that does.

1. **The static world** (buildings, rooms, terrain, lighting) is baked once into a **Scene Capsule**: a set of 360-degree RGB-D probes plus an exact 3D-ESDF. One read-only copy sits in GPU memory and every environment on the GPU reads it, so static scene memory stays O(1) in the number of environments. See [Scene Capsules](scene_capsules.md).
2. **What moves** (robot links, grasped objects, other agents) is posed each step from the simulator's link states, shaded, and depth-tested against the capsule inside the same kernels.

There is no scene graph, no draw call and no graphics API: the whole frame is computed by the CUDA operator **SplitSpace**.

## The SplitSpace operator

Source: [`src/uniraster/_csrc/splitspace_kernels.cu`](../src/uniraster/_csrc/splitspace_kernels.cu) (ABI in [`src/uniraster/_csrc/splitspace_kernels.h`](../src/uniraster/_csrc/splitspace_kernels.h)). Each step runs four kernels:

| Kernel | Grid × block | What it does |
| :--- | :--- | :--- |
| `k_build_cameras` | `(⌈N_cams/128⌉) × 128` | Builds the pinhole camera bases and maps multi-agent streams to their world (`world_idx = cam_idx / K`). |
| `k_project_and_shade_verts` | `(⌈V/128⌉, N_cams) × 128` | Moves the link vertices by their batched SE(3) poses `[N_worlds, L, 7]` and shades them (hemisphere, key and fill light, ACES tone mapping). |
| `k_bin_triangles` | `(⌈T/128⌉, N_cams) × 128` | Culls triangles outside the frustum or facing away and bins the rest into 16 × 16 screen tiles with `atomicAdd`. |
| `k_raster_lightfield_tiles` | `(num_tile_groups, N_cams) × (16, 16)` | Picks the three best visible probes once per camera tile group, intersects the view rays with their depth in up to five fixed-point steps with exact stationary-point early exit, and z-buffers dynamic triangles (`SharedTri[32]` only in the dynamic specialization). Tile grouping adapts to camera count and resolution to preserve occupancy. |

`k_raster_tiles` is the G-buffer variant of the last kernel, used by `GBufferSplitSpaceSensor`. Light-field RGB sampling uses a shared CUDA RGBA8 texture with hardware bilinear filtering when the capsule layout is supported; depth remains manually filtered with the discontinuity gate, and unsupported layouts use the original global-memory RGB sampler.

## UniSim batch renderer

`uniraster.create_batch_renderer()` exposes the standalone sensor through UniSim's
backend-neutral `BatchRenderer` contract. `materialize()` binds one canonical
`RenderSceneDescription`; `bind_cameras()` converts static geoms to a Scene Capsule
and dynamic geoms to one shared mesh per body. Fixed and body-mounted cameras use
only OpenGL axes and are resolved on the cold path, where their offsets and clipping
planes are uploaded once into device-resident buffers. Tensor pose updates retain
caller-owned `pos_w` and `quat_w` views, while rendering converts coordinates into
preallocated scratch on the caller's current stream. The full tensor output and each
requested row-count selection are persistent renderer-owned buffers. No NumPy pose,
host image, or host-device conversion path is provided.

The UniSim adapter currently supports CUDA, a shared vertical FOV across each bound
camera set, and no transparency or camera filters. Unsupported features fail closed
through the declared `RendererCapabilities`.

## Code layout

```text
UniRaster/
├── src/uniraster/
│   ├── _csrc/             # packaged CUDA and Metal sources; the only native source copy
│   ├── sensors/
│   │   ├── config.py      # camera configuration and shared data
│   │   ├── geometry.py    # DynamicMeshRegistry
│   │   ├── transforms.py  # quaternion operations
│   │   ├── lightfield.py  # standalone CUDA sensor
│   │   ├── gbuffer.py     # CUDA G-buffer compositor
│   │   └── metal.py       # native Metal implementations
│   ├── ops/               # native compiler/loader and ESDFCollider
│   ├── batch_render.py    # UniSim BatchRenderer lifecycle and persistent outputs
│   ├── _scene.py          # cold-path UniSim scene-to-mesh conversion
│   ├── baker/             # capsule bakers: meshes on any CUDA GPU
│   ├── world/             # SceneCapsule loader and checks, WorldMutator
│   └── cli.py             # uniraster info | compile | inspect | smoke-test
├── scripts/
│   ├── examples/          # runnable examples; mujoco_demo.py is a demo-only MuJoCo bridge
│   └── benchmarks/        # throughput and 3D-ESDF benchmarks
├── tests/
└── docs/
```

At runtime `uniraster.ops.compiler` looks for a prebuilt library in `uniraster/_bin/` first, then for a cached build in `$UNIRASTER_CACHE_DIR`, and otherwise compiles the packaged `uniraster/_csrc/splitspace_kernels.cu` with `nvcc` for the GPU in use. Editable installs and wheels use the same native source path, so packaging no longer copies sources between directories.
