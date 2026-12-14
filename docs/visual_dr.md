# Visual Domain Randomization (DR)

UniRaster supports episode-constant visual domain randomization on both native backends. The implementation is ported from [SpatialRT's Visual DR](https://github.com/xkqin/SpatialRT) and adapted to UniRaster's CUDA and Metal light-field/G-buffer pipelines. Here **DR means domain randomization**, not deferred rendering.

## What is randomized

| Stage | Scope | Parameters |
| --- | --- | --- |
| Camera mounting | Per camera, constant within an episode | Position offset, roll/pitch/yaw offset |
| Camera intrinsics | Per camera, constant within an episode | FOV/focal length and principal point `(cx, cy)` |
| Dynamic-link material | Per world and link | Multiplicative tint or full RGB override, roughness |
| Key light | Per world | Direction and exposure |
| Procedural tabletop | Per world | Wood, matte pad, checkerboard, terrazzo; palette, scale, contrast |
| Photometric observation | Per camera; noise changes per frame | Exposure, white balance, brightness, contrast, gamma, saturation, hue, blur, vignette, shot/read noise |
| Depth observation | Per camera; noise changes per frame | Range clipping, distance-dependent noise, edge/patch dropout, quantization |

Randomization is sampled by `VisualDRController` and stored in device-resident vectors. CUDA consumes those vectors directly. Metal uses the same controller on CPU tensors and passes contiguous NumPy views to native shared buffers. Materials, lighting, camera intrinsics, and tabletop materials are evaluated during native rendering; photometric and depth degradation run as a separate native sensor pass.

## Quick start

```python
import uniraster
from uniraster import VisualDRCfg

registry = uniraster.DynamicMeshRegistry()
registry.add_procedural_tabletop(size_xy_m=(1.2, 1.4), z_top_m=0.0)
registry.add_cylinder_link(0.06, 0.36, name="robot_arm_link")
registry.add_box_link((0.14, 0.14, 0.14), name="target_cube")

cfg = uniraster.SplitSpaceCameraCfg(
    capsule_path="scene.npz",
    width=128,
    height=128,
    visual_dr=VisualDRCfg.tabletop_manipulation_preset(seed=42),
)
sensor = uniraster.SplitSpaceSensor(
    cfg,
    num_envs=64,
    device="cuda:0",  # use "metal" on macOS
    dynamic_meshes=registry,
)

obs = sensor.render_from_isaac_states(base_pos_w, base_quat_wxyz, dynamic_link_states_w=links)
clean_rgb = sensor.data.output["clean_rgb"]
clean_depth = sensor.data.output["clean_depth"]
observed_depth = sensor.data.output["distance_to_image_plane"]
K = sensor.data.intrinsic_matrices  # [N, 3, 3]
```

`obs` contains the randomized observation. `clean_rgb` and `clean_depth` are the native render **before photometric/depth-sensor degradation**, so privileged critics, collision checks, and visibility oracles can retain unmodified depth. The clean render still includes enabled camera, material, lighting, and tabletop randomization.

For RGB-D navigation, use `VisualDRCfg.navigation_rgbd_preset(...)`. For fine-grained control, construct `VisualDRCfg` directly; all options are documented by its dataclass fields in `uniraster.sensors.visual_dr`.

## Reset semantics

```python
sensor.reset(seed=123)  # Resample every world/camera and replay a seeded sequence.
sensor.reset(env_ids=[1, 3])  # Resample two worlds and all cameras belonging to them.
sensor.reset(cam_ids=[1, 5])  # Camera-only reset; world-shared materials stay unchanged.
sensor.reset([], seed=999)  # Strict no-op.
```

With `cams_per_world > 1`, material, light, and tabletop parameters are shared by cameras in the same world. Camera mounting, intrinsics, and sensor parameters remain per-camera. A full reset with the same seed reproduces episode parameters and subsequent per-frame sensor noise within a backend. CUDA and Metal use backend-native Torch generators, so cross-backend bit-identical random draws are not promised.

## Light-field Mode B vs. G-buffer Mode A

- **Light-field `SplitSpaceSensor` (Mode B)** supports all DR factors, including camera extrinsics and intrinsics, because rays and dynamic geometry are rendered for the active camera.
- **G-buffer `GBufferSplitSpaceSensor` (Mode A)** supports dynamic materials, lighting, tabletop, and sensor post-DR. Camera geometry jitter is rejected with `ValueError`: moving the camera would misalign dynamic foreground geometry with its fixed-viewpoint pre-rendered background.

`GBufferSplitSpaceSensor` accepts `visual_dr=...` and `max_depth_m=...` as keyword-only arguments after the existing `device` argument, preserving the legacy positional API.

## Procedural tabletop

Call `DynamicMeshRegistry.add_procedural_tabletop(...)` to register a world-space box with the procedural material marker. Its top surface is evaluated in world coordinates, avoiding image-space overlays. `tabletop_styles` accepts any subset of:

- `0`: wood
- `1`: matte pad
- `2`: checkerboard
- `3`: terrazzo

Other link materials can be tinted or replaced by name/index using `full_color_link_names` and `full_color_link_indices`.

## Default-off compatibility

`SplitSpaceCameraCfg.visual_dr` defaults to `None`, and `VisualDRCfg.enabled` defaults to `False`. In either case UniRaster uses the original native entry points, allocates no observation post-DR buffer, and produces bit-exact output relative to the unrandomized path. The default camera principal point remains the image center.

## Actual native-render matrices

![Metal and CUDA Visual DR comparison](images/visual-dr/visual_dr_metal_cuda.png)

The compressed comparison above shows actual output from both native backends. [PR #7](https://github.com/unilabsim/uniraster/pull/7) hosts all seven full-resolution matrices as GitHub attachments, including end-to-end DR, every independent DR factor, and depth-sensor noise/dropout from the same deterministic scene. Keeping the detailed matrices as attachments avoids adding them to the source repository and its Git history.

## Reproduce the matrices

The showcase uses one capsule, one procedural tabletop, four dynamic objects, four episodes, and seed `2026` on each backend. PNG output requires the `media` extra; `--capture-only` writes native FP16 captures without Pillow.

```bash
# macOS / Metal
uv run --extra media python scripts/examples/visual_dr_showcase.py \
  --backend metal --output-dir build/visual-dr

# Linux / CUDA, in an environment with the media extra installed
python scripts/examples/visual_dr_showcase.py \
  --backend cuda --output-dir build/visual-dr

# Assemble the comparison after both backends have produced captures
uv run --extra media python scripts/examples/visual_dr_showcase.py \
  --combine --output-dir build/visual-dr
```

Run the controller and real native-render regression tests with:

```bash
pytest tests/test_visual_dr.py -q
```
