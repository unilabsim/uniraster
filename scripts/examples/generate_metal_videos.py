# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate real UniRaster Metal videos, with and without MuJoCo CPU physics.

Run from the repository root:
    uv run python -m scripts.examples.generate_metal_videos

Every RGB and depth pixel is read back from the native Metal renderer. The only
CPU-generated imagery is the static scene capsule / G-buffer background, which is
the same precomputed-scene input contract used by the normal renderer.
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
from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco
from uniraster.baker.mesh_baker import _cubemap_ray_dirs_rh
from uniraster.sensors import DynamicMeshRegistry, SplitSpaceCameraCfg

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "metal_videos"
FPS = 24


def normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float32,
    )


def quat_euler(pitch: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0], dtype=np.float32)
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], dtype=np.float32)
    return quat_mul_wxyz(qz, qy)


def camera_pose(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Returns an OpenGL camera quaternion and its forward/right/up basis."""
    eye = np.asarray(eye, dtype=np.float32)
    fwd = normalize(np.asarray(target, dtype=np.float32) - eye)
    right = normalize(np.cross(fwd, np.array([0, 0, 1], dtype=np.float32)))
    up = normalize(np.cross(right, fwd))
    # OpenGL local axes are +X right, +Y up, and -Z forward.
    rot = np.stack([right, up, -fwd], axis=1).astype(np.float64)
    trace = float(np.trace(rot))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = np.array(
            [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s]
        )
    else:
        i = int(np.argmax(np.diag(rot)))
        if i == 0:
            s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2
            q = np.array(
                [
                    (rot[2, 1] - rot[1, 2]) / s,
                    0.25 * s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                ]
            )
        elif i == 1:
            s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2
            q = np.array(
                [
                    (rot[0, 2] - rot[2, 0]) / s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    0.25 * s,
                    (rot[1, 2] + rot[2, 1]) / s,
                ]
            )
        else:
            s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2
            q = np.array(
                [
                    (rot[1, 0] - rot[0, 1]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                    (rot[1, 2] + rot[2, 1]) / s,
                    0.25 * s,
                ]
            )
    return eye, normalize(q.astype(np.float32)), (fwd, right, up)


def camera_deg(eye: np.ndarray, quat: np.ndarray, basis: tuple[np.ndarray, ...]) -> np.ndarray:
    fwd, right, up = basis
    pitch = math.degrees(math.asin(float(np.clip(fwd[2], -1, 1))))
    yaw = math.degrees(math.atan2(float(-fwd[1]), float(fwd[0])))
    roll = math.degrees(math.atan2(float(-right[2]), float(up[2])))
    return np.array([[eye[0] * 100, -eye[1] * 100, eye[2] * 100, pitch, yaw, roll]], dtype=np.float32)


def to_lh_poses(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float32)
    pos = states[:, :3]
    q = states[:, 3:7]
    return np.stack(
        [pos[:, 0] * 100, -pos[:, 1] * 100, pos[:, 2] * 100, -q[:, 1], q[:, 2], -q[:, 3], q[:, 0]], axis=-1
    )[None].astype(np.float32)


def uv_sphere(radius: float, rings: int = 16, sectors: int = 24) -> tuple[np.ndarray, np.ndarray]:
    vertices = [[0.0, 0.0, radius]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        for s in range(sectors):
            theta = 2 * math.pi * s / sectors
            vertices.append(
                [
                    radius * math.sin(phi) * math.cos(theta),
                    radius * math.sin(phi) * math.sin(theta),
                    radius * math.cos(phi),
                ]
            )
    vertices.append([0.0, 0.0, -radius])
    bottom = len(vertices) - 1
    faces: list[list[int]] = []
    for s in range(sectors):
        faces.append([0, 1 + s, 1 + (s + 1) % sectors])
    for r in range(rings - 2):
        a = 1 + r * sectors
        b = a + sectors
        for s in range(sectors):
            n = (s + 1) % sectors
            faces.extend([[a + s, b + s, b + n], [a + s, b + n, a + n]])
    last = 1 + (rings - 2) * sectors
    for s in range(sectors):
        faces.append([bottom, last + (s + 1) % sectors, last + s])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def ray_boxes(origins: np.ndarray, dirs: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.where(np.abs(dirs) > 1e-8, dirs, 1e-8)
    lo = (center - half - origins) * inv
    hi = (center + half - origins) * inv
    near = np.maximum.reduce(np.minimum(lo, hi), axis=-1)
    far = np.minimum.reduce(np.maximum(lo, hi), axis=-1)
    return np.where((far >= near) & (far > 0), np.maximum(near, 1e-4), np.inf)


def trace_room(origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CPU analytic room capture used only to create renderer background inputs."""
    shape = dirs.shape[:-1]
    o = np.broadcast_to(origins, shape + (3,)).reshape(-1, 3).astype(np.float32)
    d = normalize(dirs.reshape(-1, 3).astype(np.float32))
    best = np.full(len(d), 8.0, dtype=np.float32)
    rgb = np.stack([0.36 - 0.10 * d[:, 2], 0.50 - 0.06 * d[:, 2], 0.68 + 0.06 * d[:, 2]], axis=-1).astype(
        np.float32
    )
    rgb = np.clip(rgb, 0, 1)

    def apply(mask: np.ndarray, t: np.ndarray, color: np.ndarray) -> None:
        nonlocal best, rgb
        hit = mask & np.isfinite(t) & (t > 0.01) & (t < best)
        best[hit] = t[hit]
        rgb[hit] = color[hit]

    floor_t = (0.0 - o[:, 2]) / np.where(np.abs(d[:, 2]) > 1e-8, d[:, 2], 1e-8)
    p_floor = o + d * floor_t[:, None]
    floor_mask = (np.abs(p_floor[:, 0]) <= 3.5) & (np.abs(p_floor[:, 1]) <= 3.5)
    checker = (np.floor(p_floor[:, 0]) + np.floor(p_floor[:, 1])).astype(np.int32) % 2
    floor_color = np.where(
        checker[:, None] == 0, np.array([0.70, 0.73, 0.77]), np.array([0.30, 0.34, 0.40])
    ).astype(np.float32)
    apply(floor_mask, floor_t, floor_color)

    wall_specs = [
        (0, 3.5, np.array([0.72, 0.42, 0.30])),
        (0, -3.5, np.array([0.36, 0.52, 0.70])),
        (1, 3.5, np.array([0.66, 0.68, 0.52])),
        (1, -3.5, np.array([0.52, 0.42, 0.66])),
    ]
    for axis, wall, base_color in wall_specs:
        t = (wall - o[:, axis]) / np.where(np.abs(d[:, axis]) > 1e-8, d[:, axis], 1e-8)
        p = o + d * t[:, None]
        mask = (p[:, 2] >= 0) & (p[:, 2] <= 3.2)
        other = 1 - axis
        mask &= np.abs(p[:, other]) <= 3.5
        stripe = 0.90 + 0.10 * np.sin(p[:, other] * 4.0 + p[:, 2] * 2.0)
        apply(mask, t, np.clip(base_color[None] * stripe[:, None], 0, 1))

    boxes = [
        (np.array([-2.25, 1.65, 0.65]), np.array([0.25, 0.25, 0.65]), np.array([0.90, 0.58, 0.18])),
        (np.array([2.25, -1.65, 0.85]), np.array([0.25, 0.25, 0.85]), np.array([0.20, 0.65, 0.62])),
        (np.array([0.0, 2.55, 0.18]), np.array([0.85, 0.45, 0.18]), np.array([0.48, 0.50, 0.56])),
    ]
    for center, half, color in boxes:
        t = ray_boxes(o, d, center, half)
        apply(np.isfinite(t), t, np.broadcast_to(color, (len(d), 3)))

    return rgb.reshape(shape + (3,)), best.reshape(shape)


def make_room_capsule(path: Path, face_res: int = 64) -> Path:
    if path.exists():
        return path
    probe_pos = np.asarray(
        [[x, y, 1.35] for y in (-2.4, -1.2, 0.0, 1.2, 2.4) for x in (-2.4, -1.2, 0.0, 1.2, 2.4)],
        dtype=np.float32,
    )
    dirs = _cubemap_ray_dirs_rh(face_res, torch.device("cpu")).numpy()
    rgb = np.empty((len(probe_pos), 6, face_res, face_res, 3), dtype=np.float32)
    radial = np.empty((len(probe_pos), 6, face_res, face_res), dtype=np.float32)
    for i, pos in enumerate(probe_pos):
        rgb[i], radial[i] = trace_room(np.broadcast_to(pos, dirs.shape), dirs)
    uniraster.SceneCapsule(
        probe_pos,
        (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8),
        radial.astype(np.float32) * 100,
    ).save(path)
    return path


def depth_color(depth: np.ndarray, max_depth: float = 6.0) -> np.ndarray:
    d = np.clip(depth.astype(np.float32) / max_depth, 0, 1)
    anchors = np.array([0.0, 0.2, 0.45, 0.7, 1.0])
    colors = np.array(
        [[18, 24, 72], [32, 100, 190], [32, 190, 180], [235, 205, 60], [225, 65, 45]], dtype=np.float32
    )
    out = np.stack([np.interp(d, anchors, colors[:, c]) for c in range(3)], axis=-1)
    out[depth <= 0] = 0
    return out.astype(np.uint8)


def annotate_frame(frame: torch.Tensor, title: str, frame_idx: int, seconds: float) -> np.ndarray:
    rgb = (frame[0, ..., :3].float().clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)
    depth = frame[0, ..., 3].float().numpy()
    h, w = depth.shape
    canvas = Image.new("RGB", (2 * w + 12, h + 54), (17, 21, 29))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    small = ImageFont.load_default(size=12)
    draw.text((8, 6), title, fill=(235, 239, 245), font=font)
    draw.text((w + 18, 7), f"t={seconds:04.2f}s  frame={frame_idx:03d}", fill=(150, 170, 195), font=small)
    canvas.paste(Image.fromarray(rgb), (0, 30))
    canvas.paste(Image.fromarray(depth_color(depth)), (w + 12, 30))
    draw.text((8, h + 36), "Metal RGB", fill=(190, 205, 220), font=small)
    draw.text(
        (w + 20, h + 36), f"Planar depth 0-6m | mean {depth.mean():.2f}m", fill=(190, 205, 220), font=small
    )
    return np.asarray(canvas)


def write_video(
    name: str, title: str, frames: int, width: int, height: int, render_fn: Callable[[int], torch.Tensor]
) -> dict[str, Any]:
    path = OUT_DIR / f"{name}.mp4"
    start = time.perf_counter()
    preview: Image.Image | None = None
    depth_min, depth_max = math.inf, -math.inf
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
            result = render_fn(i)
            depth = result[..., 3].float().numpy()
            depth_min = min(depth_min, float(depth.min()))
            depth_max = max(depth_max, float(depth.max()))
            annotated = annotate_frame(result, title, i, i / FPS)
            writer.append_data(annotated)
            if i == frames // 2:
                preview = Image.fromarray(annotated.copy())
            if i % 24 == 23:
                print(f"  {name}: {i + 1}/{frames} frames", flush=True)
    if preview is not None:
        preview.save(OUT_DIR / f"{name}_preview.png")
    elapsed = time.perf_counter() - start
    metadata = {
        "file": path.name,
        "frames": frames,
        "fps": FPS,
        "render_resolution": [width, height],
        "video_resolution": list(annotated.shape[1::-1]),
        "seconds": round(frames / FPS, 3),
        "depth_min_m": round(depth_min, 4),
        "depth_max_m": round(depth_max, 4),
        "generation_seconds": round(elapsed, 3),
        "frames_per_second": round(frames / elapsed, 2),
    }
    print(f"  wrote {path.name}: {metadata['frames_per_second']} generation FPS", flush=True)
    return metadata


def standalone_lightfield(capsule: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    reg = DynamicMeshRegistry()
    reg.add_box_link((0.48, 0.48, 0.48), color_rgb=(0.90, 0.16, 0.10), name="red_box")
    v, f = uv_sphere(0.32)
    reg.add_link_mesh(v, f, color_rgb=(0.12, 0.78, 0.32), roughness=0.25, name="green_sphere")
    reg.add_cylinder_link(0.24, 0.80, color_rgb=(0.12, 0.38, 0.92), name="blue_cylinder")
    reg.add_box_link((0.30, 0.30, 0.30), color_rgb=(0.94, 0.70, 0.12), name="gold_box")
    cfg = SplitSpaceCameraCfg(capsule, width=width, height=height, fov_deg=74, offset_pos=(0, 0, 0))
    sensor = uniraster.SplitSpaceSensor(cfg, 1, device="metal", dynamic_meshes=reg)

    def render(i: int) -> torch.Tensor:
        t = i / FPS
        a = -1.15 + 0.34 * t
        # Stay above the 1.70 m baked pillar at (2.25, -1.65); the old 1.65 m
        # orbit crossed its volume around frames 30–45 and caused false jumps.
        eye, q, _ = camera_pose(
            np.array([2.8 * math.cos(a), 2.8 * math.sin(a), 2.10]), np.array([0, 0, 0.48])
        )
        states = np.array(
            [
                [-1.10 + 0.22 * math.sin(t), -0.55, 0.28, *quat_euler(0.25 * math.sin(t), 0.8 * t)],
                [
                    0.88 * math.cos(0.8 * t),
                    0.88 * math.sin(0.8 * t),
                    0.34 + 0.16 * abs(math.sin(1.7 * t)),
                    1,
                    0,
                    0,
                    0,
                ],
                [0.65, -0.85 + 0.18 * math.cos(t), 0.43, *quat_euler(0.35 * math.sin(0.8 * t), 0.5 * t)],
                [-0.35, 1.10, 0.20 + 0.12 * math.sin(1.4 * t), *quat_euler(0.2, -0.9 * t)],
            ],
            dtype=np.float32,
        )
        return sensor.render_from_isaac_states(
            torch.from_numpy(eye[None]),
            torch.from_numpy(q[None]),
            dynamic_link_states_w=torch.from_numpy(states[None]),
        )

    try:
        return write_video(
            "standalone_lightfield", "Standalone | Light-field RGB-D", frames, width, height, render
        )
    finally:
        sensor.close()


def standalone_gbuffer(frames: int, width: int, height: int) -> dict[str, Any]:
    reg = DynamicMeshRegistry()
    reg.add_box_link((0.55, 0.55, 0.55), color_rgb=(0.84, 0.20, 0.14), name="box")
    v, f = uv_sphere(0.36, rings=12, sectors=20)
    reg.add_link_mesh(v, f, color_rgb=(0.16, 0.70, 0.84), roughness=0.22, name="sphere")
    reg.add_cylinder_link(0.22, 0.75, color_rgb=(0.75, 0.32, 0.82), name="cylinder")
    sensor = uniraster.GBufferSplitSpaceSensor(
        reg,
        np.zeros((1, height, width, 3), dtype=np.uint8),
        np.zeros((1, height, width), dtype=np.float32),
        1,
        fov_deg=70,
        device="metal",
    )
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij"
    )

    def render(i: int) -> torch.Tensor:
        t = i / FPS
        eye, q, basis = camera_pose(
            np.array([2.6 - 0.22 * t, -2.65 + 0.12 * math.sin(t), 1.5 + 0.12 * math.sin(t)]),
            np.array([0, 0, 0.5]),
        )
        fwd, right, up = basis
        focal = 0.5 * width / math.tan(math.radians(sensor.fov_deg * 0.5))
        rx = (xx + 0.5 - 0.5 * width) / focal
        ry = (0.5 * height - yy - 0.5) / focal
        dirs = normalize(fwd + rx[..., None] * right + ry[..., None] * up)
        rgb, radial = trace_room(np.broadcast_to(eye, dirs.shape), dirs)
        sensor.bg_rgb[0] = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        sensor.bg_depth[0] = radial * (dirs * fwd).sum(axis=-1) * 100
        states = np.array(
            [
                [-0.85, -0.25, 0.32, *quat_euler(0.3 * math.sin(t), 1.1 * t)],
                [0.75 * math.cos(t), 0.75 * math.sin(t), 0.40 + 0.12 * math.sin(2 * t), 1, 0, 0, 0],
                [0.70, 0.65, 0.40, *quat_euler(0.4 * math.sin(0.7 * t), -0.5 * t)],
            ],
            dtype=np.float32,
        )
        return sensor.render(to_lh_poses(states), camera_deg(eye, q, basis))

    try:
        return write_video(
            "standalone_gbuffer", "Standalone | Live G-buffer fusion", frames, width, height, render
        )
    finally:
        sensor.close()


def mujoco_rigid(capsule: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.0208333333" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1" rgba="0.5 0.5 0.5 1"/>
        <body name="red_box" pos="-1.1 -0.35 1.55"><freejoint/><geom type="box" size="0.25 0.25 0.25" mass="1" rgba="0.9 0.12 0.08 1"/></body>
        <body name="green_sphere" pos="0.1 0.35 1.9"><freejoint/><geom type="sphere" size="0.32" mass="0.8" rgba="0.1 0.8 0.3 1"/></body>
        <body name="blue_capsule" pos="1.1 -0.15 1.45"><freejoint/><geom type="capsule" size="0.20 0.35" mass="1.2" rgba="0.1 0.35 0.9 1"/></body>
      </worldbody>
    </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    for name, velocity in [
        ("red_box", [0.30, 0.08, 0.2, 0.8, 0.4, 0.6]),
        ("green_sphere", [-0.15, -0.12, 0.0, 0.3, 0.5, 0.2]),
        ("blue_capsule", [-0.25, 0.10, 0.3, 1.0, 0.2, 0.7]),
    ]:
        # In this model free joints are anonymous; body order gives their DOF addresses.
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        jadr = int(model.body_jntadr[bid])
        dof_adr = int(model.jnt_dofadr[jadr])
        data.qvel[dof_adr : dof_adr + 6] = velocity
    mujoco.mj_forward(model, data)
    bridge = attach_uniraster_to_mujoco(
        model,
        capsule,
        num_envs=1,
        width=width,
        height=height,
        fov_deg=72,
        offset_pos=(0, 0, 0),
        device="metal",
    )

    def render(i: int) -> torch.Tensor:
        t = i / FPS
        a = -1.0 + 0.12 * math.sin(0.5 * t)
        eye, q, _ = camera_pose(
            np.array([3.0 * math.cos(a), 3.0 * math.sin(a), 2.05]), np.array([0, 0, 0.55])
        )
        result = bridge.render_mjdata_batch(data, cam_pos_w=eye, cam_quat_wxyz=q)
        mujoco.mj_step(model, data)
        mujoco.mj_step(model, data)
        return result

    try:
        return write_video(
            "mujoco_rigid_bodies", "MuJoCo CPU | Free rigid bodies", frames, width, height, render
        )
    finally:
        bridge.close()


def mujoco_arm(capsule: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.0208333333"/>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1"/>
        <body name="base" pos="0 0 0.18">
          <geom type="cylinder" size="0.38 0.18" rgba="0.18 0.20 0.24 1"/>
          <body name="shoulder" pos="0 0 0.34">
            <joint name="shoulder_joint" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
            <geom type="capsule" size="0.13" fromto="0 0 0 0 0 0.85" rgba="0.85 0.24 0.12 1"/>
            <body name="elbow" pos="0 0 0.85">
              <joint name="elbow_joint" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
              <geom type="capsule" size="0.11" fromto="0 0 0 0.65 0 0" rgba="0.12 0.52 0.88 1"/>
              <body name="wrist" pos="0.65 0 0">
                <joint name="wrist_joint" type="hinge" axis="0 0 1" range="-2 2"/>
                <geom type="capsule" size="0.09" fromto="0 0 0 0.38 0 0" rgba="0.18 0.80 0.48 1"/>
                <geom type="sphere" size="0.14" pos="0.38 0 0" rgba="0.95 0.72 0.12 1"/>
              </body>
            </body>
          </body>
        </body>
        <body name="target" pos="1.15 -0.65 0.28"><geom type="box" size="0.20 0.20 0.28" rgba="0.62 0.30 0.82 1"/></body>
      </worldbody>
      <actuator>
        <motor name="shoulder_motor" joint="shoulder_joint" gear="24" ctrlrange="-1.2 1.2"/>
        <motor name="elbow_motor" joint="elbow_joint" gear="18" ctrlrange="-1.8 1.8"/>
        <motor name="wrist_motor" joint="wrist_joint" gear="8" ctrlrange="-2 2"/>
      </actuator>
    </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bridge = attach_uniraster_to_mujoco(
        model,
        capsule,
        num_envs=1,
        width=width,
        height=height,
        fov_deg=70,
        offset_pos=(0, 0, 0),
        device="metal",
    )

    def render(i: int) -> torch.Tensor:
        t = i / FPS
        data.ctrl[:] = (0.72 * math.sin(1.1 * t), 0.95 * math.sin(1.4 * t + 0.4), 1.4 * math.sin(1.8 * t))
        a = -1.30 + 0.16 * math.sin(0.4 * t)
        eye, q, _ = camera_pose(
            np.array([2.7 * math.cos(a), 2.7 * math.sin(a), 1.65]), np.array([0.2, 0, 0.72])
        )
        result = bridge.render_mjdata_batch(data, cam_pos_w=eye, cam_quat_wxyz=q)
        mujoco.mj_step(model, data)
        mujoco.mj_step(model, data)
        return result

    try:
        return write_video(
            "mujoco_articulated_arm", "MuJoCo CPU | Actuated 3-joint arm", frames, width, height, render
        )
    finally:
        bridge.close()


def make_overview(names: list[str], frames: int) -> None:
    readers = [imageio.get_reader(OUT_DIR / f"{name}.mp4") for name in names]
    path = OUT_DIR / "metal_mujoco_showcase.mp4"
    try:
        first = [np.asarray(r.get_data(0)) for r in readers]
        cell_h, cell_w = first[0].shape[:2]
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
                cells = [np.asarray(r.get_data(i)) for r in readers]
                top = np.concatenate([cells[0], cells[1]], axis=1)
                bottom = np.concatenate([cells[2], cells[3]], axis=1)
                writer.append_data(np.concatenate([top, bottom], axis=0))
        Image.fromarray(
            np.concatenate(
                [np.concatenate([first[0], first[1]], axis=1), np.concatenate([first[2], first[3]], axis=1)],
                axis=0,
            )
        ).save(OUT_DIR / "metal_mujoco_showcase_preview.png")
        print(f"  wrote {path.name} ({cell_w * 2}x{cell_h * 2})", flush=True)
    finally:
        for reader in readers:
            reader.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument(
        "--only",
        choices=[
            "standalone_lightfield",
            "standalone_gbuffer",
            "mujoco_rigid_bodies",
            "mujoco_articulated_arm",
        ],
        action="append",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    capsule = make_room_capsule(OUT_DIR / "procedural_room_capsule_25x64.npz")
    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "standalone_lightfield": lambda: standalone_lightfield(capsule, args.frames, args.width, args.height),
        "standalone_gbuffer": lambda: standalone_gbuffer(args.frames, args.width, args.height),
        "mujoco_rigid_bodies": lambda: mujoco_rigid(capsule, args.frames, args.width, args.height),
        "mujoco_articulated_arm": lambda: mujoco_arm(capsule, args.frames, args.width, args.height),
    }
    selected = args.only or list(jobs)
    metadata: list[dict[str, Any]] = []
    for name in selected:
        print(f"[Metal video] {name}", flush=True)
        metadata.append(jobs[name]())
    if not args.only:
        make_overview(list(jobs), args.frames)
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "backend": "UniRaster native Metal",
                "device": "Apple Metal system default",
                "mujoco_version": mujoco.__version__,
                "torch_version": torch.__version__,
                "videos": metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
