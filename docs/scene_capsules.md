# Scene Capsules Specification & Baking Guide

UniRaster replaces per-environment static triangle/BVH replication with a single read-only **Scene Capsule** (`.npz`) shared in GPU HBM across all $N = 1 \dots 65,536$ parallel environments ($O(1)$ static scene memory!).

---

## 1. Binary Format Specification (`.npz`)

Every UniRaster Scene Capsule is a standard compressed NumPy archive validated by `uniraster.SceneCapsule`:

| Key | Shape | Dtype | Units & Frame | Description |
| :--- | :--- | :--- | :--- | :--- |
| `probes_pos_m` | `(P, 3)` | `float32` | Meters, Right-Handed (`+X, +Y, +Z`) | 3D world centers of $P$ sparse spherical light-field probes |
| `probes_rgb_u8` | `(P, 6, S, S, 3)` | `uint8` | sRGB `[0..255]` | Watertight 6-face $90^\circ$ FOV cubemap radiance (`+X, -X, +Y, -Y, +Z, -Z`) |
| `probes_rad_cm` | `(P, 6, S, S)` | `float32` | Centimeters (Euclidean radial) | Exact radial distance $\|\mathbf{X} - \mathbf{P}_k\|_2$ from probe center to static surface |
| `esdf_m` *(optional)* | `(Nx, Ny, Nz)` | `float32` | Meters | Exact Euclidean Distance Transform (3D-ESDF) obstacle clearance grid |
| `esdf_bounds_m` *(optional)* | `(6,)` | `float32` | Meters | `[xmin, xmax, ymin, ymax, zmin, zmax]` bounding box of `esdf_m` |

Inspect any capsule from the CLI:
```bash
uniraster inspect my_scene_capsule.npz
```

---

## 2. Baking Capsules on Non-RTX GPUs (`A100 / A800 / H100 / H800`)

You do **not** need an RTX GPU to create Scene Capsules. `bake_capsule_from_mesh_gpu` traces 6-face spherical probes with directional sun shadows, sky hemisphere GI, ACES filmic tone-mapping, and an Exact-EDT 3D-ESDF directly in PyTorch CUDA on any datacenter GPU in **2–4 seconds**:

```python
import numpy as np
from uniraster import load_obj_or_stl_mesh, bake_capsule_from_mesh_gpu

verts_m, tris = load_obj_or_stl_mesh("warehouse_floor.obj")
probes_m = np.array(
    [[x, y, 1.2] for x in np.linspace(-6.0, 6.0, 4) for y in np.linspace(-6.0, 6.0, 4)],
    dtype=np.float32,
)

bake_capsule_from_mesh_gpu(
    verts_m=verts_m,
    tris=tris,
    probe_positions_m=probes_m,
    out_capsule_path="warehouse_capsule.npz",
    face_res=256,
    esdf_res_m=0.10,
    device="cuda:0",
    cast_sun_shadows=True,
)
```

---

## 3. Zero-Extra-VRAM Multi-Camera Sharing

When a robot carries multiple cameras (e.g., `over_shoulder_left`, `over_shoulder_right`, and `wrist_cam`), call `cam0.export_shared_tensors()` and pass `shared_scene_tensors=...` to subsequent `SplitSpaceSensor` instances so all cameras share one physical copy of the probes, ESDF, and dynamic link vertex buffers in GPU HBM.
