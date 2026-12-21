# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate a complex, physics-driven MuJoCo CPU + native Metal RGB-D showcase.

Run from the repository root after `uv sync --extra mujoco --extra media`:
    uv run --with imageio python -m scripts.examples.generate_mujoco_showcase

Four independent MuJoCo models run at 120 Hz with five physics steps per video
frame. Static collision geometry is mirrored into analytic scene capsules. Every
rendered RGB-D pixel comes from the native Metal backend; no MuJoCo/EGL renderer
or prerecorded imagery is used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import uniraster
from scripts.examples.generate_metal_videos import annotate_frame, camera_pose, normalize, ray_boxes
from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco
from uniraster.baker.mesh_baker import _cubemap_ray_dirs_rh

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "mujoco_showcase"
FPS = 24
PHYSICS_HZ = 120
SUBSTEPS = PHYSICS_HZ // FPS
PROBE_FACE_RES = 256
PROBE_SAMPLES = 25
Box = tuple[np.ndarray, np.ndarray, np.ndarray]


def box(
    center: tuple[float, float, float], half: tuple[float, float, float], color: tuple[float, float, float]
) -> Box:
    return (
        np.asarray(center, dtype=np.float32),
        np.asarray(half, dtype=np.float32),
        np.asarray(color, dtype=np.float32),
    )


def static_boxes(kind: str) -> list[Box]:
    if kind == "workcell":
        return [
            box((0, 0, 0.72), (1.05, 0.75, 0.06), (0.32, 0.38, 0.46)),
            *[
                box((x, y, 0.36), (0.07, 0.07, 0.36), (0.16, 0.20, 0.26))
                for x in (-0.90, 0.90)
                for y in (-0.60, 0.60)
            ],
            box((-1.55, 0.85, 0.25), (0.38, 0.32, 0.25), (0.16, 0.48, 0.78)),
            box((1.55, 0.85, 0.25), (0.38, 0.32, 0.25), (0.82, 0.30, 0.18)),
            box((0, 2.65, 0.95), (1.45, 0.28, 0.95), (0.20, 0.25, 0.32)),
            *[
                box((x, 2.30, z), (0.28, 0.18, 0.18), color)
                for x, z, color in [
                    (-0.9, 0.45, (0.78, 0.62, 0.16)),
                    (0, 0.85, (0.18, 0.62, 0.72)),
                    (0.9, 1.25, (0.62, 0.28, 0.72)),
                ]
            ],
        ]
    if kind == "warehouse":
        return [
            *[
                box((x, y, 1.0), (0.72, 0.34, 1.0), (0.22, 0.28, 0.36))
                for x in (-2.1, 0.0, 2.1)
                for y in (-3.8, 3.8)
            ],
            *[
                box((x, y, z), (0.48, 0.28, 0.16), color)
                for x, y, z, color in [
                    (-2.1, -3.8, 0.35, (0.80, 0.52, 0.16)),
                    (0, -3.8, 0.85, (0.18, 0.58, 0.76)),
                    (2.1, 3.8, 1.35, (0.72, 0.30, 0.20)),
                    (-2.1, 3.8, 1.35, (0.26, 0.66, 0.42)),
                    (0, 3.8, 0.35, (0.62, 0.38, 0.72)),
                ]
            ],
        ]
    if kind == "arena":
        return [
            box((-2.2, -1.8, 0.22), (0.22, 0.22, 0.22), (0.90, 0.42, 0.12)),
            box((2.2, -1.8, 0.22), (0.22, 0.22, 0.22), (0.90, 0.42, 0.12)),
            box((-2.2, 1.8, 0.22), (0.22, 0.22, 0.22), (0.14, 0.56, 0.82)),
            box((2.2, 1.8, 0.22), (0.22, 0.22, 0.22), (0.14, 0.56, 0.82)),
            box((0, 2.8, 0.35), (1.1, 0.20, 0.35), (0.24, 0.32, 0.42)),
        ]
    if kind == "steps":
        return [
            box((-1.2, 0, 0.12), (0.42, 1.0, 0.12), (0.22, 0.48, 0.72)),
            box((-0.4, 0, 0.24), (0.42, 1.0, 0.24), (0.24, 0.62, 0.54)),
            box((0.4, 0, 0.36), (0.42, 1.0, 0.36), (0.78, 0.56, 0.18)),
            box((1.2, 0, 0.48), (0.42, 1.0, 0.48), (0.78, 0.30, 0.20)),
            box((-2.4, 1.9, 0.30), (0.55, 0.40, 0.30), (0.32, 0.38, 0.48)),
            box((2.4, -1.9, 0.30), (0.55, 0.40, 0.30), (0.32, 0.38, 0.48)),
        ]
    raise ValueError(kind)


def trace_scene(
    origins: np.ndarray, dirs: np.ndarray, boxes: list[Box], kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic static-scene capture; dynamic objects are added later by Metal."""
    shape = dirs.shape[:-1]
    o = np.broadcast_to(origins, shape + (3,)).reshape(-1, 3).astype(np.float32)
    d = normalize(dirs.reshape(-1, 3).astype(np.float32))
    best = np.full(len(d), 10.0, dtype=np.float32)
    rgb = np.tile(np.array([0.24, 0.32, 0.44], dtype=np.float32), (len(d), 1))

    def apply(mask: np.ndarray, t: np.ndarray, color: np.ndarray) -> None:
        nonlocal best, rgb
        hit = mask & np.isfinite(t) & (t > 0.01) & (t < best)
        best[hit] = t[hit]
        rgb[hit] = color[hit]

    floor_t = -o[:, 2] / np.where(np.abs(d[:, 2]) > 1e-8, d[:, 2], 1e-8)
    p_floor = o + d * floor_t[:, None]
    floor_mask = (np.abs(p_floor[:, 0]) <= 4.5) & (np.abs(p_floor[:, 1]) <= 4.5)
    checker = (np.floor(p_floor[:, 0] * 1.5) + np.floor(p_floor[:, 1] * 1.5)).astype(np.int32) % 2
    floor_color = np.where(
        checker[:, None] == 0, np.array([0.57, 0.62, 0.68]), np.array([0.25, 0.31, 0.39])
    ).astype(np.float32)
    if kind == "warehouse":
        lanes = (np.abs(np.abs(p_floor[:, 1]) - 1.45) < 0.055) | (np.abs(p_floor[:, 0]) < 0.045)
        floor_color[lanes] = (0.88, 0.66, 0.16)
    elif kind == "arena":
        ring = np.abs(np.linalg.norm(p_floor[:, :2], axis=1) - 1.5) < 0.045
        floor_color[ring] = (0.80, 0.74, 0.42)
    apply(floor_mask, floor_t, floor_color)

    wall_colors = [(0.68, 0.40, 0.28), (0.30, 0.46, 0.64), (0.54, 0.62, 0.48), (0.50, 0.38, 0.62)]
    for axis, wall, base_color in [
        (0, 4.5, wall_colors[0]),
        (0, -4.5, wall_colors[1]),
        (1, 4.5, wall_colors[2]),
        (1, -4.5, wall_colors[3]),
    ]:
        t = (wall - o[:, axis]) / np.where(np.abs(d[:, axis]) > 1e-8, d[:, axis], 1e-8)
        p = o + d * t[:, None]
        other = 1 - axis
        mask = (p[:, 2] >= 0) & (p[:, 2] <= 3.6) & (np.abs(p[:, other]) <= 4.5)
        stripe = 0.88 + 0.12 * np.sin(p[:, other] * 3.0 + p[:, 2] * 2.2)
        apply(mask, t, np.clip(np.asarray(base_color)[None] * stripe[:, None], 0, 1))
    for center, half, color in boxes:
        apply(np.ones(len(d), dtype=bool), ray_boxes(o, d, center, half), np.broadcast_to(color, (len(d), 3)))
    return rgb.reshape(shape + (3,)), best.reshape(shape)


def make_capsule(kind: str, probe_pos: np.ndarray, face_res: int = PROBE_FACE_RES) -> Path:
    """Bake sharp static lightfields at the actual showcase camera positions."""
    probe_pos = np.asarray(probe_pos, dtype=np.float32).reshape(-1, 3)
    if len(probe_pos) == 0:
        raise ValueError("At least one camera-aligned probe is required")
    path = OUT_DIR / f"{kind}_capsule_path{len(probe_pos)}x{face_res}.npz"
    if path.exists():
        return path
    print(f"  baking {kind}: {len(probe_pos)} camera-aligned probes, {face_res}x{face_res} faces", flush=True)
    dirs = _cubemap_ray_dirs_rh(face_res, torch.device("cpu")).numpy()
    boxes = static_boxes(kind)
    rgb = np.empty((len(probe_pos), 6, face_res, face_res, 3), dtype=np.float32)
    radial = np.empty((len(probe_pos), 6, face_res, face_res), dtype=np.float32)
    for i, pos in enumerate(probe_pos):
        rgb[i], radial[i] = trace_scene(np.broadcast_to(pos, dirs.shape), dirs, boxes, kind)
        if i % 8 == 7 or i + 1 == len(probe_pos):
            print(f"    {kind}: baked {i + 1}/{len(probe_pos)}", flush=True)
    uniraster.SceneCapsule(
        probe_pos, (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), radial.astype(np.float32) * 100
    ).save(path)
    return path


def sample_frame_indices(frames: int) -> np.ndarray:
    return np.unique(np.linspace(0, frames - 1, min(PROBE_SAMPLES, frames)).round().astype(int))


def workcell_eye(t: float) -> np.ndarray:
    return np.array(
        [3.1 * math.cos(-0.8 + 0.10 * t), 3.1 * math.sin(-0.8 + 0.10 * t), 2.35], dtype=np.float32
    )


def chain_eye(t: float) -> np.ndarray:
    return np.array(
        [3.55 * math.cos(-1.15 + 0.08 * t), 3.55 * math.sin(-1.15 + 0.08 * t), 2.85], dtype=np.float32
    )


def static_geom_xml(kind: str) -> str:
    parts = [
        '<geom name="floor" type="plane" size="5 5 0.1" friction="0.9 0.02 0.005" rgba="0.4 0.45 0.5 1"/>'
    ]
    for i, (center, half, color) in enumerate(static_boxes(kind)):
        parts.append(
            f'<geom name="static_{i}" type="box" pos="{center[0]} {center[1]} {center[2]}" '
            f'size="{half[0]} {half[1]} {half[2]}" rgba="{color[0]} {color[1]} {color[2]} 1"/>'
        )
    return "\n".join(parts)


def model_xml(kind: str, body: str, actuators: str = "") -> Any:
    xml = f"""
    <mujoco>
      <option timestep="{1.0 / PHYSICS_HZ:.10f}" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
      <default><geom condim="4" friction="0.8 0.02 0.005"/></default>
      <worldbody>{static_geom_xml(kind)}{body}</worldbody>
      <actuator>{actuators}</actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def arm_xml(prefix: str, pos: tuple[float, float, float], quat: str) -> tuple[str, str]:
    p = prefix
    body = f"""
    <body name="{p}_base" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat}">
      <geom type="cylinder" size="0.24 0.10" rgba="0.16 0.20 0.26 1"/>
      <body name="{p}_turntable" pos="0 0 0.12">
        <joint name="{p}_yaw" type="hinge" axis="0 0 1" range="-2.5 2.5"/>
        <geom type="cylinder" size="0.17 0.10" rgba="0.78 0.34 0.12 1"/>
        <body name="{p}_shoulder" pos="0 0 0.18">
          <joint name="{p}_shoulder_joint" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
          <geom type="capsule" size="0.085" fromto="0 0 0 0 0 0.52" rgba="0.86 0.38 0.12 1"/>
          <body name="{p}_elbow" pos="0 0 0.52">
            <joint name="{p}_elbow_joint" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
            <geom type="capsule" size="0.072" fromto="0 0 0 0.50 0 0" rgba="0.12 0.50 0.84 1"/>
            <body name="{p}_wrist" pos="0.50 0 0">
              <joint name="{p}_wrist_joint" type="hinge" axis="0 0 1" range="-2 2"/>
              <geom type="capsule" size="0.06" fromto="0 0 0 0.22 0 0" rgba="0.16 0.72 0.42 1"/>
              <body name="{p}_finger_l" pos="0.22 0.065 0">
                <joint name="{p}_grip_l" type="slide" axis="0 1 0" range="-0.06 0.06"/>
                <geom type="box" size="0.07 0.025 0.045" rgba="0.82 0.84 0.88 1"/>
              </body>
              <body name="{p}_finger_r" pos="0.22 -0.065 0">
                <joint name="{p}_grip_r" type="slide" axis="0 1 0" range="-0.06 0.06"/>
                <geom type="box" size="0.07 0.025 0.045" rgba="0.82 0.84 0.88 1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""
    act = f"""
      <position joint="{p}_yaw" kp="12" ctrlrange="-2.5 2.5"/>
      <position joint="{p}_shoulder_joint" kp="18" ctrlrange="-1.2 1.2"/>
      <position joint="{p}_elbow_joint" kp="16" ctrlrange="-1.8 1.8"/>
      <position joint="{p}_wrist_joint" kp="8" ctrlrange="-2 2"/>
      <position joint="{p}_grip_l" kp="5" ctrlrange="-0.06 0.06"/>
      <position joint="{p}_grip_r" kp="5" ctrlrange="-0.06 0.06"/>"""
    return body, act


def workcell_model() -> Any:
    left, la = arm_xml("left", (-0.88, 0.10, 0.88), "1 0 0 0")
    right, ra = arm_xml("right", (0.88, 0.10, 0.88), "0 0 0 1")
    palette = [
        (0.90, 0.16, 0.10),
        (0.12, 0.72, 0.34),
        (0.12, 0.38, 0.90),
        (0.92, 0.68, 0.12),
        (0.62, 0.28, 0.78),
        (0.10, 0.70, 0.72),
        (0.86, 0.42, 0.18),
    ]
    objects = []
    positions = [
        (-0.45, -0.40),
        (0, -0.42),
        (0.43, -0.35),
        (-0.30, 0.05),
        (0.25, 0.03),
        (-0.48, 0.42),
        (0.42, 0.40),
    ]
    for i, ((x, y), color) in enumerate(zip(positions, palette, strict=True)):
        shape = (
            'type="sphere" size="0.115"'
            if i % 3 == 1
            else 'type="cylinder" size="0.10 0.12"'
            if i % 3 == 2
            else 'type="box" size="0.11 0.11 0.11"'
        )
        objects.append(
            f'<body name="part_{i}" pos="{x} {y} {1.08 + 0.05 * i}"><freejoint/>'
            f'<geom {shape} mass="0.25" rgba="{color[0]} {color[1]} {color[2]} 1"/></body>'
        )
    return model_xml("workcell", left + right + "\n".join(objects), la + ra)


def quadruped_model() -> Any:
    legs = []
    acts = []
    for name, x, y in [("fl", 0.34, -0.22), ("fr", 0.34, 0.22), ("bl", -0.34, -0.22), ("br", -0.34, 0.22)]:
        legs.append(f"""
        <body name="hip_{name}" pos="{x} {y} -0.06">
          <joint name="hip_{name}_joint" type="hinge" axis="0 1 0" range="-1.1 1.1"/>
          <geom type="capsule" size="0.055" fromto="0 0 0 0 0 -0.30" rgba="0.18 0.46 0.78 1"/>
          <body name="knee_{name}" pos="0 0 -0.30">
            <joint name="knee_{name}_joint" type="hinge" axis="0 1 0" range="-1.4 1.4"/>
            <geom type="capsule" size="0.045" fromto="0 0 0 0 0 -0.30" rgba="0.16 0.70 0.48 1"/>
            <geom type="sphere" size="0.065" pos="0 0 -0.30" rgba="0.14 0.16 0.20 1"/>
          </body>
        </body>""")
        acts.extend(
            [
                f'<position joint="hip_{name}_joint" kp="20" ctrlrange="-1.1 1.1"/>',
                f'<position joint="knee_{name}_joint" kp="18" ctrlrange="-1.4 1.4"/>',
            ]
        )
    body = f"""
    <body name="quadruped_torso" pos="0 0 0.68">
      <freejoint/>
      <geom type="box" size="0.43 0.25 0.12" rgba="0.82 0.34 0.12 1"/>
      <geom type="box" size="0.20 0.18 0.08" pos="0.32 0 0.13" rgba="0.16 0.20 0.28 1"/>
      <geom type="cylinder" size="0.07 0.06" pos="0.34 0 0.25" rgba="0.90 0.70 0.14 1"/>
      {"".join(legs)}
    </body>"""
    model = model_xml("arena", body, "".join(acts))
    data = mujoco.MjData(model)
    for name in ("fl", "fr", "bl", "br"):
        data.qpos[
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"hip_{name}_joint")]
        ] = -0.18
        data.qpos[
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"knee_{name}_joint")]
        ] = 0.42
    return model, data


def robot_xml(
    index: int, pos: tuple[float, float, float], color: tuple[float, float, float]
) -> tuple[str, str]:
    p = f"robot_{index}"
    body = f"""
    <body name="{p}_chassis" pos="{pos[0]} {pos[1]} {pos[2]}">
      <freejoint/>
      <geom type="box" size="0.26 0.19 0.09" rgba="{color[0]} {color[1]} {color[2]} 1"/>
      <geom type="cylinder" size="0.075 0.06" pos="0.02 0 0.14" rgba="0.16 0.20 0.26 1"/>
      <geom type="sphere" size="0.055" pos="0.20 0 -0.10" rgba="0.15 0.17 0.20 1"/>
      <body name="{p}_wheel_l" pos="0 0.22 -0.05">
        <joint name="{p}_wheel_l_joint" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="0.12 0.05" quat="0.7071068 0.7071068 0 0" rgba="0.10 0.12 0.16 1"/>
      </body>
      <body name="{p}_wheel_r" pos="0 -0.22 -0.05">
        <joint name="{p}_wheel_r_joint" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="0.12 0.05" quat="0.7071068 0.7071068 0 0" rgba="0.10 0.12 0.16 1"/>
      </body>
    </body>"""
    act = (
        f'<velocity joint="{p}_wheel_l_joint" kv="4" ctrlrange="-10 10"/>'
        f'<velocity joint="{p}_wheel_r_joint" kv="4" ctrlrange="-10 10"/>'
    )
    return body, act


def warehouse_model() -> Any:
    robots = []
    acts = []
    specs = [
        ((-1.5, -0.8, 0.19), (0.82, 0.24, 0.12)),
        ((0.1, 0.65, 0.19), (0.12, 0.56, 0.84)),
        ((1.4, -0.25, 0.19), (0.16, 0.68, 0.40)),
    ]
    for i, (pos, color) in enumerate(specs):
        body, act = robot_xml(i, pos, color)
        robots.append(body)
        acts.append(act)
    crates = []
    crate_pos = [
        (-0.8, -0.2),
        (-0.35, 0.15),
        (0.55, -0.55),
        (0.95, 0.45),
        (-1.7, 0.65),
        (1.8, 0.85),
        (-0.2, -1.25),
        (0.65, 1.35),
    ]
    for i, (x, y) in enumerate(crate_pos):
        crates.append(
            f'<body name="crate_{i}" pos="{x} {y} {0.45 + 0.04 * (i % 3)}"><freejoint/>'
            f'<geom type="box" size="0.16 0.16 0.16" mass="0.6" rgba="0.72 0.48 0.20 1"/></body>'
        )
    return model_xml("warehouse", "".join(robots + crates), "".join(acts))


def chain_model() -> Any:
    palette = [
        (0.90, 0.16, 0.10),
        (0.12, 0.72, 0.34),
        (0.12, 0.38, 0.90),
        (0.92, 0.68, 0.12),
        (0.62, 0.28, 0.78),
        (0.10, 0.70, 0.72),
    ]
    bodies = []
    for i in range(24):
        x = -1.45 + (i % 6) * 0.55
        y = -0.60 + ((i // 6) % 4) * 0.40
        z = 1.35 + (i // 6) * 0.30 + (i % 2) * 0.10
        color = palette[i % len(palette)]
        shape = (
            'type="sphere" size="0.13"'
            if i % 3 == 0
            else 'type="capsule" size="0.10 0.13"'
            if i % 3 == 1
            else 'type="box" size="0.12 0.12 0.12"'
        )
        bodies.append(
            f'<body name="falling_{i}" pos="{x} {y} {z}"><freejoint/>'
            f'<geom {shape} mass="0.35" rgba="{color[0]} {color[1]} {color[2]} 1"/></body>'
        )
    return model_xml("steps", "".join(bodies))


def capture_video(
    name: str,
    title: str,
    model: Any,
    data: Any,
    bridge: Any,
    render: Callable[[int, Any], torch.Tensor],
    frames: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    path = OUT_DIR / f"{name}.mp4"
    start = time.perf_counter()
    qpos0 = data.qpos.copy()
    xpos0 = data.xpos.copy()
    depth_min, depth_max = math.inf, -math.inf
    preview = None
    with imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    ) as writer:
        for i in range(frames):
            result = render(i, bridge)
            depth = result[..., 3].float().numpy()
            depth_min = min(depth_min, float(depth.min()))
            depth_max = max(depth_max, float(depth.max()))
            annotated = annotate_frame(result, title, i, i / FPS)
            writer.append_data(annotated)
            if i == frames // 2:
                preview = Image.fromarray(annotated.copy())
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model, data)
            if i % 48 == 47:
                print(f"  {name}: {i + 1}/{frames}", flush=True)
    if preview is not None:
        preview.save(OUT_DIR / f"{name}_preview.png")
    displacement = np.linalg.norm(data.xpos - xpos0, axis=-1)
    elapsed = time.perf_counter() - start
    metadata = {
        "file": path.name,
        "frames": frames,
        "fps": FPS,
        "seconds": frames / FPS,
        "render_resolution": [width, height],
        "video_resolution": list(annotated.shape[1::-1]),
        "physics_hz": PHYSICS_HZ,
        "physics_substeps_per_frame": SUBSTEPS,
        "nbody": int(model.nbody),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "free_joints": int(sum(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)),
        "qpos_l2_change": float(np.linalg.norm(data.qpos - qpos0)),
        "max_body_displacement_m": float(displacement.max()),
        "depth_min_m": round(depth_min, 4),
        "depth_max_m": round(depth_max, 4),
        "generation_seconds": round(elapsed, 3),
        "generation_fps": round(frames / elapsed, 2),
    }
    print(
        f"  wrote {name}: qpos Δ={metadata['qpos_l2_change']:.3f}, "
        f"max body travel={metadata['max_body_displacement_m']:.3f} m",
        flush=True,
    )
    return metadata


def camera(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eye_out, quat, _ = camera_pose(np.asarray(eye, dtype=np.float32), np.asarray(target, dtype=np.float32))
    return eye_out, quat


def apply_quadruped_controls(data: Any, t: float) -> None:
    for leg, phase in enumerate((0.0, math.pi, math.pi, 0.0)):
        data.ctrl[2 * leg] = -0.18 + 0.48 * math.sin(2 * math.pi * 1.25 * t + phase)
        data.ctrl[2 * leg + 1] = 0.48 + 0.34 * math.sin(2 * math.pi * 1.25 * t + phase + 0.65)


def quadruped_eye(model: Any, data: Any, t: float) -> np.ndarray:
    torso = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "quadruped_torso")]
    a = -0.75 + 0.09 * t
    return torso + np.array([2.35 * math.cos(a), 2.35 * math.sin(a), 1.35], dtype=np.float32)


def quadruped_probe_positions(model: Any, initial: Any, frames: int) -> np.ndarray:
    """Replay the deterministic gait once so probes include the torso's real motion."""
    data = mujoco.MjData(model)
    data.qpos[:] = initial.qpos
    mujoco.mj_forward(model, data)
    sample_indices = set(sample_frame_indices(frames).tolist())
    probes = []
    for i in range(frames):
        t = i / FPS
        apply_quadruped_controls(data, t)
        if i in sample_indices:
            probes.append(quadruped_eye(model, data, t).copy())
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
    return np.asarray(probes, dtype=np.float32)


def scene_workcell(frames: int, width: int, height: int) -> dict[str, Any]:
    model = workcell_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    probes = np.asarray([workcell_eye(i / FPS) for i in sample_frame_indices(frames)], dtype=np.float32)
    bridge = attach_uniraster_to_mujoco(
        model,
        make_capsule("workcell", probes),
        width=width,
        height=height,
        fov_deg=64,
        offset_pos=(0, 0, 0),
        device="metal",
    )

    def render(i: int, bridge: Any) -> torch.Tensor:
        t = i / FPS
        for arm, phase in ((0, 0.0), (6, math.pi)):
            data.ctrl[arm : arm + 6] = (
                0.42 * math.sin(0.9 * t + phase),
                0.62 * math.sin(1.1 * t + phase),
                0.82 * math.sin(1.35 * t + 0.4 + phase),
                1.1 * math.sin(1.6 * t + phase),
                0.04 * math.sin(2.0 * t + phase),
                -0.04 * math.sin(2.0 * t + phase),
            )
        eye, q = camera(workcell_eye(t), [0, 0, 0.82])
        return bridge.render(data, cam_pos_w=eye, cam_quat_wxyz=q)

    try:
        return capture_video(
            "mujoco_dual_arm_workcell",
            "Dual arms | 12 DoF + 7 parts",
            model,
            data,
            bridge,
            render,
            frames,
            width,
            height,
        )
    finally:
        bridge.close()


def scene_quadruped(frames: int, width: int, height: int) -> dict[str, Any]:
    model, data = quadruped_model()
    mujoco.mj_forward(model, data)
    probes = quadruped_probe_positions(model, data, frames)
    bridge = attach_uniraster_to_mujoco(
        model,
        make_capsule("arena", probes),
        width=width,
        height=height,
        fov_deg=62,
        offset_pos=(0, 0, 0),
        device="metal",
    )

    def render(i: int, bridge: Any) -> torch.Tensor:
        t = i / FPS
        apply_quadruped_controls(data, t)
        torso = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "quadruped_torso")]
        eye, q = camera(quadruped_eye(model, data, t), torso + [0, 0, -0.12])
        return bridge.render(data, cam_pos_w=eye, cam_quat_wxyz=q)

    try:
        return capture_video(
            "mujoco_quadruped_gait",
            "Quadruped | 8-DoF contact gait",
            model,
            data,
            bridge,
            render,
            frames,
            width,
            height,
        )
    finally:
        bridge.close()


def scene_warehouse(frames: int, width: int, height: int) -> dict[str, Any]:
    model = warehouse_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    probes = np.asarray([[2.8, -2.8, 3.0]], dtype=np.float32)
    bridge = attach_uniraster_to_mujoco(
        model,
        make_capsule("warehouse", probes),
        width=width,
        height=height,
        fov_deg=80,
        offset_pos=(0, 0, 0),
        device="metal",
    )
    chassis_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"robot_{i}_chassis") for i in range(3)]

    def render(i: int, bridge: Any) -> torch.Tensor:
        t = i / FPS
        for robot in range(3):
            speed = 5.0 + 0.8 * math.sin(0.8 * t + robot)
            turn = 1.25 * math.sin(0.65 * t + robot * 1.8)
            data.ctrl[2 * robot : 2 * robot + 2] = (speed + turn, speed - turn)
        center = data.xpos[chassis_ids].mean(axis=0)
        eye, q = camera([2.8, -2.8, 3.0], center + [0, 0, 0.10])
        return bridge.render(data, cam_pos_w=eye, cam_quat_wxyz=q)

    try:
        return capture_video(
            "mujoco_warehouse_fleet",
            "Warehouse | 3 robots + 8 crates",
            model,
            data,
            bridge,
            render,
            frames,
            width,
            height,
        )
    finally:
        bridge.close()


def scene_chain(frames: int, width: int, height: int) -> dict[str, Any]:
    model = chain_model()
    data = mujoco.MjData(model)
    for i in range(24):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"falling_{i}_free")
        if jid < 0:
            jid = int(model.body_jntadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"falling_{i}")])
        dof = int(model.jnt_dofadr[jid])
        data.qvel[dof : dof + 6] = (0.10 * math.sin(i), 0.08 * math.cos(i), 0, 0.35, 0.25, 0.20)
    mujoco.mj_forward(model, data)
    probes = np.asarray([chain_eye(i / FPS) for i in sample_frame_indices(frames)], dtype=np.float32)
    bridge = attach_uniraster_to_mujoco(
        model,
        make_capsule("steps", probes),
        width=width,
        height=height,
        fov_deg=70,
        offset_pos=(0, 0, 0),
        device="metal",
    )

    def render(i: int, bridge: Any) -> torch.Tensor:
        t = i / FPS
        eye, q = camera(chain_eye(t), [0, 0, 0.62])
        return bridge.render(data, cam_pos_w=eye, cam_quat_wxyz=q)

    try:
        return capture_video(
            "mujoco_chain_reaction",
            "Chain reaction | 24 rigid bodies",
            model,
            data,
            bridge,
            render,
            frames,
            width,
            height,
        )
    finally:
        bridge.close()


def make_overview(names: list[str], frames: int) -> None:
    readers = [imageio.get_reader(OUT_DIR / f"{name}.mp4") for name in names]
    path = OUT_DIR / "mujoco_complex_showcase.mp4"
    header, footer = 58, 38
    try:
        first = [np.asarray(reader.get_data(0)) for reader in readers]
        cell_h, cell_w = first[0].shape[:2]
        canvas_w, grid_h = 2 * cell_w, 2 * cell_h
        font = ImageFont.load_default(size=20)
        small = ImageFont.load_default(size=13)
        with imageio.get_writer(
            path,
            fps=FPS,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        ) as writer:
            for i in range(frames):
                cells = [np.asarray(reader.get_data(i)) for reader in readers]
                grid = np.concatenate(
                    [np.concatenate(cells[:2], axis=1), np.concatenate(cells[2:], axis=1)], axis=0
                )
                canvas = Image.new("RGB", (canvas_w, grid_h + header + footer), (12, 18, 28))
                canvas.paste(Image.fromarray(grid), (0, header))
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (16, 10), "UniRaster + MuJoCo | Complex Physics Showcase", fill=(238, 243, 250), font=font
                )
                draw.text(
                    (canvas_w - 250, 16),
                    f"t = {i / FPS:04.2f} s  |  frame {i:03d}",
                    fill=(130, 170, 210),
                    font=small,
                )
                draw.text(
                    (16, grid_h + header + 10),
                    "120 Hz CPU physics | Native Metal RGB-D | 4 worlds | No EGL / OpenGL",
                    fill=(160, 185, 210),
                    font=small,
                )
                writer.append_data(np.asarray(canvas))
                if i == frames // 2:
                    canvas.save(OUT_DIR / "mujoco_complex_showcase_preview.png")
        print(f"  wrote {path.name} ({canvas_w}x{grid_h + header + footer})", flush=True)
    finally:
        for reader in readers:
            reader.close()


def validate_videos(metadata: list[dict[str, Any]], width: int, height: int) -> None:
    results = []
    for item in metadata + [{"file": "mujoco_complex_showcase.mp4"}]:
        path = OUT_DIR / item["file"]
        frames = [np.asarray(frame, dtype=np.uint8) for frame in imageio.read(path)]
        changes = []
        for i in range(1, len(frames)):
            if item["file"] == "mujoco_complex_showcase.mp4":
                a, b = frames[i - 1].astype(np.float32), frames[i].astype(np.float32)
            else:
                a = frames[i - 1][30 : 30 + height, :width].astype(np.float32)
                b = frames[i][30 : 30 + height, :width].astype(np.float32)
            changes.append(float(np.abs(a - b).mean()))
        results.append(
            {
                "file": path.name,
                "frames": len(frames),
                "bytes": path.stat().st_size,
                "resolution": list(frames[0].shape[1::-1]),
                "max_consecutive_rgb_mae": max(changes),
                "mean_consecutive_rgb_mae": float(np.mean(changes)),
                "max_change_transition": f"{int(np.argmax(changes))}->{int(np.argmax(changes)) + 1}",
            }
        )
    (OUT_DIR / "validation.json").write_text(json.dumps({"videos": results}, indent=2), encoding="utf-8")
    for result in results:
        print(
            f"  validated {result['file']}: max frame Δ={result['max_consecutive_rgb_mae']:.2f}", flush=True
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=144)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--only", choices=["workcell", "quadruped", "warehouse", "chain"], action="append")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "workcell": lambda: scene_workcell(args.frames, args.width, args.height),
        "quadruped": lambda: scene_quadruped(args.frames, args.width, args.height),
        "warehouse": lambda: scene_warehouse(args.frames, args.width, args.height),
        "chain": lambda: scene_chain(args.frames, args.width, args.height),
    }
    selected = args.only or list(jobs)
    metadata = []
    for name in selected:
        print(f"[MuJoCo showcase] {name}", flush=True)
        metadata.append(jobs[name]())
    if not args.only:
        make_overview([str(item["file"]).removesuffix(".mp4") for item in metadata], args.frames)
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "backend": "UniRaster native Metal",
                "physics": "MuJoCo CPU",
                "probe_layout": "camera-aligned",
                "probe_face_resolution": PROBE_FACE_RES,
                "probe_samples_per_moving_camera": PROBE_SAMPLES,
                "mujoco_version": mujoco.__version__,
                "torch_version": torch.__version__,
                "videos": metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    validate_videos(metadata, args.width, args.height)
    print(f"Saved showcase to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
