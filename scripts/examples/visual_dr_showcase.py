# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Render reproducible Visual DR matrices on Metal or CUDA.

Examples:
    python scripts/examples/visual_dr_showcase.py --backend metal --output-dir build/visual-dr
    python scripts/examples/visual_dr_showcase.py --backend cuda --output-dir build/visual-dr
    python scripts/examples/visual_dr_showcase.py --combine --output-dir build/visual-dr

Every displayed RGB/depth tile comes from the native SplitSpace kernels. The script
also saves the FP16 captures so the cross-backend figure can be assembled offline.
"""

from __future__ import annotations

import argparse
import math
import platform
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import uniraster
from uniraster import DynamicMeshRegistry, SplitSpaceCameraCfg, VisualDRCfg

if TYPE_CHECKING:
    from PIL import ImageFont

SEED = 2026
N = 4
WIDTH = 192
HEIGHT = 160
TILE_W = 192
TILE_H = 160


def _look_at_quaternion(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    back = -forward
    up = np.cross(back, right)
    rot = np.stack([right, up, back], axis=1)
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s]
        )
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        quat = np.array(
            [(rot[2, 1] - rot[1, 2]) / s, 0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s]
        )
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        quat = np.array(
            [(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s]
        )
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        quat = np.array(
            [(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s]
        )
    return (quat / np.linalg.norm(quat)).astype(np.float32)


def _registry() -> DynamicMeshRegistry:
    reg = DynamicMeshRegistry()
    reg.add_procedural_tabletop(size_xy_m=(1.30, 1.40), z_top_m=0.0)
    reg.add_cylinder_link(0.055, 0.34, color_rgb=(0.72, 0.76, 0.82), name="robot_arm_link")
    reg.add_box_link((0.13, 0.13, 0.13), color_rgb=(0.88, 0.16, 0.10), name="target_cube")
    reg.add_box_link((0.10, 0.16, 0.09), color_rgb=(0.12, 0.62, 0.28), name="obstacle_box")
    reg.add_cylinder_link(0.065, 0.10, color_rgb=(0.90, 0.68, 0.12), name="distractor_cylinder")
    return reg


def _make_capsule(path: Path) -> None:
    # A deterministic, neutral static capsule; all foreground pixels are native geometry.
    rgb = np.empty((1, 6, 8, 8, 3), dtype=np.uint8)
    for face in range(6):
        for y in range(8):
            value = 72 + 7 * y + 5 * face
            rgb[0, face, y, :, :] = (value, min(value + 10, 255), min(value + 18, 255))
    uniraster.SceneCapsule(
        probes_pos_m=np.zeros((1, 3), dtype=np.float32),
        probes_rgb_u8=rgb,
        probes_rad_cm=np.full((1, 6, 8, 8), 500.0, dtype=np.float32),
    ).save(path)


def _render(backend: str, capsule: Path, dr: VisualDRCfg | None) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device("cpu" if backend == "metal" else "cuda:0")
    cfg = SplitSpaceCameraCfg(
        capsule_path=capsule,
        width=WIDTH,
        height=HEIGHT,
        fov_deg=68.0,
        offset_pos=(0.0, 0.0, 0.0),
        contact_shadow=True,
        visual_dr=dr,
    )
    sensor = uniraster.SplitSpaceSensor(cfg, N, backend, _registry())
    position = np.array([-0.88, 0.0, 0.68], dtype=np.float32)
    target = np.array([0.20, 0.0, 0.07], dtype=np.float32)
    pos = torch.tensor(np.tile(position, (N, 1)), device=dev)
    quat = torch.tensor(np.tile(_look_at_quaternion(position, target), (N, 1)), device=dev)
    link_positions = np.array(
        [
            [0.22, 0.0, 0.0],
            [0.16, -0.22, 0.17],
            [0.37, 0.11, 0.065],
            [0.02, 0.20, 0.045],
            [0.46, -0.18, 0.05],
        ],
        dtype=np.float32,
    )
    links = torch.zeros((N, 5, 7), dtype=torch.float32, device=dev)
    links[..., :3] = torch.tensor(link_positions, device=dev)
    links[..., 3] = 1.0
    obs = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    clean = sensor.data.output["clean_rgbd"]
    obs_np = obs.float().cpu().numpy().copy()
    clean_np = clean.float().cpu().numpy().copy()
    close = getattr(sensor, "close", None)
    if close is not None:
        close()
    return obs_np, clean_np


def _depth_rgb(depth: np.ndarray) -> np.ndarray:
    anchors = (
        np.array(
            [[15, 24, 64], [24, 90, 160], [24, 180, 190], [70, 205, 110], [245, 210, 65], [190, 45, 35]],
            dtype=np.float32,
        )
        / 255.0
    )
    valid = depth > 0.01
    t = np.clip((depth - 0.15) / 1.60, 0.0, 1.0) * (len(anchors) - 1)
    lo = np.floor(t).astype(np.int32)
    hi = np.minimum(lo + 1, len(anchors) - 1)
    frac = (t - lo)[..., None]
    rgb = anchors[lo] * (1.0 - frac) + anchors[hi] * frac
    rgb[~valid] = 0.0
    return rgb.astype(np.float32)


def _rgb8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    from PIL import ImageFont

    candidates = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "Arial Bold.ttf" if bold else "Arial.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _matrix(path: Path, title: str, columns: list[str], images: np.ndarray, backend: str) -> None:
    from PIL import Image, ImageDraw

    rows = images.shape[0]
    margin, header, row_header, footer = 22, 82, 116, 40
    width = margin * 2 + row_header + len(columns) * TILE_W
    height = header + rows * (TILE_H + 28) + footer
    canvas = Image.new("RGB", (width, height), (15, 19, 27))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 16), title, font=_font(25, True), fill=(240, 244, 250))
    for col, label in enumerate(columns):
        x = margin + row_header + col * TILE_W
        draw.text((x + 6, 52), label, font=_font(14, True), fill=(171, 194, 220))
    for row in range(rows):
        y = header + row * (TILE_H + 28)
        draw.text((margin, y + 55), f"Episode {row}", font=_font(15, True), fill=(210, 218, 229))
        draw.text((margin, y + 78), f"seed {SEED}", font=_font(12), fill=(128, 145, 168))
        for col in range(len(columns)):
            x = margin + row_header + col * TILE_W
            tile = Image.fromarray(_rgb8(images[row, col])).resize(
                (TILE_W - 6, TILE_H), Image.Resampling.LANCZOS
            )
            canvas.paste(tile, (x, y))
    draw.text(
        (margin, height - 28),
        f"UniRaster native {backend.upper()} kernels | deterministic episode reset | depth: fixed 0.15-1.75 m scale",
        font=_font(12),
        fill=(128, 145, 168),
    )
    canvas.save(path)


def _render_capture(backend: str, output: Path, *, make_images: bool = True) -> None:
    output.mkdir(parents=True, exist_ok=True)
    capsule = output / f"scene_{backend}.npz"
    _make_capsule(capsule)

    baseline, _ = _render(backend, capsule, None)
    full_cfg = VisualDRCfg.tabletop_manipulation_preset(seed=SEED)
    full_cfg.depth_randomize_strength = False
    full_cfg.depth_patch_dropout_prob = 0.08
    full_cfg.depth_edge_dropout_prob = 0.70
    full_cfg.rgb_shot_noise_std = 0.018
    full_cfg.rgb_read_noise_std = 0.009
    full_obs, full_clean = _render(backend, capsule, full_cfg)
    overview = np.stack(
        [
            baseline[..., :3],
            full_clean[..., :3],
            full_obs[..., :3],
            _depth_rgb(full_obs[..., 3]),
            _depth_rgb(full_clean[..., 3]),
        ],
        axis=1,
    )
    if make_images:
        _matrix(
            output / f"visual_dr_overview_{backend}.png",
            f"Visual Domain Randomization - {backend.upper()}",
            ["No DR RGB", "3D DR RGB", "Full DR RGB", "Observed depth", "Clean depth"],
            overview,
            backend,
        )

    component_cfgs = [
        None,
        VisualDRCfg(
            enabled=True,
            seed=SEED,
            extrinsics_pos_jitter_m=(0.035, 0.035, 0.025),
            extrinsics_rpy_jitter_deg=(3.0, 3.0, 3.0),
            fov_jitter_deg=5.0,
            principal_point_jitter_px=(7.0, 5.0),
        ),
        VisualDRCfg(
            enabled=True,
            seed=SEED,
            enable_link_material_dr=True,
            link_tint_range=(0.55, 1.35),
            full_color_link_names=("target", "obstacle", "distractor"),
        ),
        VisualDRCfg(
            enabled=True, seed=SEED, key_light_dir_jitter_deg=28.0, key_light_exposure_range=(0.68, 1.32)
        ),
    ]
    for style in range(4):
        component_cfgs.append(
            VisualDRCfg(enabled=True, seed=SEED, enable_tabletop_dr=True, tabletop_styles=(style,))
        )
    component_cfgs.append(
        VisualDRCfg(
            enabled=True,
            seed=SEED,
            enable_photometric_dr=True,
            exposure_gain_range=(0.72, 1.28),
            white_balance_jitter=0.22,
            brightness_jitter=0.06,
            contrast_range=(0.78, 1.25),
            gamma_range=(0.78, 1.22),
            saturation_range=(0.65, 1.35),
            hue_jitter_deg=16.0,
            blur_range=(0.0, 0.45),
            vignette_range=(0.05, 0.28),
            rgb_shot_noise_std=0.018,
            rgb_read_noise_std=0.010,
        )
    )
    component_images = []
    for cfg in component_cfgs:
        obs, clean = _render(backend, capsule, cfg)
        component_images.append((obs if cfg is not None and cfg.has_sensor_post_dr else clean)[..., :3])
    components = np.stack(component_images, axis=1)
    if make_images:
        _matrix(
            output / f"visual_dr_components_{backend}.png",
            f"Independent Visual DR Factors - {backend.upper()}",
            [
                "Reference",
                "Camera",
                "Materials",
                "Key light",
                "Wood",
                "Matte pad",
                "Checker",
                "Terrazzo",
                "Photometric",
            ],
            components,
            backend,
        )

    _, sensor_clean = _render(backend, capsule, None)
    mild = VisualDRCfg(
        enabled=True,
        seed=SEED,
        enable_depth_dr=True,
        depth_randomize_strength=False,
        depth_noise_base_m=0.001,
        depth_noise_quad_m=0.001,
        depth_edge_dropout_prob=0.10,
        depth_patch_dropout_prob=0.01,
    )
    severe = VisualDRCfg(
        enabled=True,
        seed=SEED,
        enable_depth_dr=True,
        depth_randomize_strength=False,
        depth_noise_base_m=0.008,
        depth_noise_quad_m=0.010,
        depth_edge_dropout_prob=0.90,
        depth_patch_dropout_prob=0.15,
        depth_quant_step_m=0.008,
    )
    mild_obs, _ = _render(backend, capsule, mild)
    severe_obs, _ = _render(backend, capsule, severe)
    dropout = np.repeat((severe_obs[..., 3:4] <= 0.01).astype(np.float32), 3, axis=-1)
    dropout[..., 0] *= 0.15
    dropout[..., 1] *= 0.85
    dropout[..., 2] *= 0.85
    depth_images = np.stack(
        [
            sensor_clean[..., :3],
            _depth_rgb(sensor_clean[..., 3]),
            _depth_rgb(mild_obs[..., 3]),
            _depth_rgb(severe_obs[..., 3]),
            dropout,
        ],
        axis=1,
    )
    if make_images:
        _matrix(
            output / f"visual_dr_depth_{backend}.png",
            f"Depth Sensor Noise and Dropout - {backend.upper()}",
            ["Clean RGB", "Clean depth", "Mild noise", "Strong + quantize", "Dropout mask"],
            depth_images,
            backend,
        )

    np.savez_compressed(
        output / f"visual_dr_capture_{backend}.npz",
        baseline=baseline.astype(np.float16),
        full_obs=full_obs.astype(np.float16),
        full_clean=full_clean.astype(np.float16),
        overview=overview.astype(np.float16),
        components=components.astype(np.float16),
        depth_images=depth_images.astype(np.float16),
        seed=np.array(SEED),
    )
    capsule.unlink()


def _combine(output: Path) -> None:
    metal = np.load(output / "visual_dr_capture_metal.npz")
    cuda = np.load(output / "visual_dr_capture_cuda.npz")
    comparison = np.stack(
        [
            metal["baseline"][..., :3],
            cuda["baseline"][..., :3],
            metal["full_obs"][..., :3],
            cuda["full_obs"][..., :3],
        ],
        axis=1,
    )
    _matrix(
        output / "visual_dr_metal_cuda.png",
        "Same Scene and Seed on Both Native Backends",
        ["Metal reference", "CUDA reference", "Metal full DR", "CUDA full DR"],
        comparison.astype(np.float32),
        "METAL + CUDA",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("metal", "cuda"))
    parser.add_argument("--combine", action="store_true")
    parser.add_argument(
        "--capture-only", action="store_true", help="Save native captures without requiring Pillow"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("build/visual-dr"))
    args = parser.parse_args()
    if args.combine:
        _combine(args.output_dir)
        return
    if args.backend is None:
        parser.error("pass --backend metal/cuda or --combine")
    if args.backend == "metal" and platform.system() != "Darwin":
        parser.error("Metal rendering requires macOS")
    if args.backend == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA rendering requires a CUDA GPU")
    _render_capture(args.backend, args.output_dir, make_images=not args.capture_only)


if __name__ == "__main__":
    main()
