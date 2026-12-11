# Simulator Adaptation Guide

UniRaster decouples **contact dynamics** (computed by your preferred physics solver: `Newton / Warp` or `MuJoCo / MJX`) from **photorealistic visual & geometric synthesis** (`SplitSpace` pure-CUDA 4-kernel operator). Any simulator that exposes rigid-body or articulated link poses $\mathbf{T}_t \in \mathbb{R}^{N \times L \times 7}$ can be upgraded to million-FPS photorealistic RGB-D in **2 to 5 lines of Python**.

---

## 1. MuJoCo / MJX Demo (`scripts/examples/mujoco_demo.py`)

The `uniraster` package is simulator-agnostic: it takes camera and link poses as tensors (see section 2). [`scripts/examples/mujoco_demo.py`](../scripts/examples/mujoco_demo.py) is a demo-only bridge and is not exported by the package. MuJoCo and MJX deliver fast multi-joint contact dynamics, but visual RL in MuJoCo is traditionally bottlenecked by single-threaded OpenGL/EGL/OSMesa context switching or MJX's simplified ray-caster. `attach_uniraster_to_mujoco` extracts all dynamic body geometries directly from `mjModel` and renders batched `(N, H, W, 4)` photorealistic RGB-D directly from `mjData.xpos / mjData.xquat` (or MJX GPU arrays) with **zero EGL/OpenGL contexts**. Run examples from the repository root as `scripts.examples` modules:

```python
import mujoco
from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco
from uniraster import build_demo_arena_capsule

mj_model = mujoco.MjModel.from_xml_path("franka_tabletop.xml")
mj_datas = [mujoco.MjData(mj_model) for _ in range(256)]
for d in mj_datas:
    mujoco.mj_forward(mj_model, d)

capsule_path = build_demo_arena_capsule("/tmp/mujoco_arena.npz")

# 1-line attach: automatically parses mjGEOM_MESH / BOX / CYLINDER / CAPSULE / SPHERE from mj_model
bridge = attach_uniraster_to_mujoco(
    mj_model,
    capsule_path=capsule_path,
    num_envs=256,
    width=128,
    height=128,
    mount_body_name="hand",
    offset_pos=(0.04, 0.0, 0.06),
)

# Renders [256, 128, 128, 4] FP16 RGB-D on CUDA in < 0.3 ms!
rgbd_batch = bridge.render_mjdata_batch(mj_datas)
```

---

## 2. Adapting Any Custom Physics Engine (Newton, Warp, Brax, Genesis, PyBullet)

To connect **any** custom physics solver to UniRaster:
1. Register each articulated link or rigid object mesh once in right-handed meters (`+X fwd, +Y left, +Z up`) via `DynamicMeshRegistry` (or `load_urdf_dynamic_links("robot.urdf")`).
2. Pass your solver's link pose tensor `link_states_w` (`[N_worlds, L, 7]` float32 on CUDA: `x_m, y_m, z_m, qw, qx, qy, qz`) and camera mount pose `(base_pos_w, base_quat_wxyz)` (`[N_worlds * K, 3]`, `[N_worlds * K, 4]`) to `sensor.render_from_isaac_states(...)`:

```python
from uniraster import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor, load_urdf_dynamic_links

reg = load_urdf_dynamic_links("my_robot.urdf")
cfg = SplitSpaceCameraCfg(capsule_path="scene.npz", width=128, height=128, fov_deg=78.0, cams_per_world=1)
sensor = SplitSpaceSensor(cfg=cfg, num_envs=4096, device="cuda:0", dynamic_meshes=reg)

# Inside your RL step loop (zero CPU-GPU copies!):
rgbd_f16 = sensor.render_from_isaac_states(
    base_pos_w=cam_mount_pos_w,            # [4096, 3] meters, float32 CUDA
    base_quat_wxyz=cam_mount_quat_wxyz,    # [4096, 4] (qw, qx, qy, qz), float32 CUDA
    dynamic_link_states_w=link_poses_w,    # [4096, L, 7] meters + wxyz, float32 CUDA
)
```
