#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Render an MJWarp scene through UniSim's public batch-render contract.

This is the consumer path from physics to pixels. It uses public API only:

    unisim.create_backend("mjwarp", ..., body_state_required=True)
    unisim.require_perception_support(...)       negotiate before constructing
    unisim.perception.PerceptionStack(...)       the frozen reference consumer
    backend.get_render_cameras(...)              cold path: OpenGL camera specs
    uniraster.create_batch_renderer(...)         the plugin entry point
    renderer.bind_cameras
    stack.publish()                              hot path: one read of the pose plane
    renderer.render_tensor

The stack projects the visual scene, hands it to the factory that builds the
renderer, binds the renderer to the backend's body-pose plane, and publishes
one pose view per physics boundary. On MJWarp that view aliases the backend's
device-resident tensors, so a publication transfers nothing; the same code
binds a MuJoCo or Motrix backend, over a packed packet where the backend is a
host bridge. It checks that the frames are not degenerate and follow the
simulated poses, then measures render throughput. It needs the MJWarp runtime
(``mujoco-warp``, ``warp-lang``), MuJoCo, and an NVIDIA GPU:

    python scripts/examples/unisim_mjwarp_render_smoke.py
    python scripts/examples/unisim_mjwarp_render_smoke.py --worlds 256 1024 --size 128 256
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import unisim
from unisim.perception import PerceptionStack
from unisim.scene import SceneCfg

import uniraster

# A floor, two walls, a static table, and three free bodies in red, blue, and
# green that drop onto it. ``top`` looks exactly straight down, which is the
# pole of a yaw/roll camera decomposition.
SCENE = """<mujoco model='uniraster-mjwarp-render-smoke'>
  <option timestep='0.01'/>
  <worldbody>
    <geom name='floor' type='plane' size='4 4 0.05' rgba='0.35 0.45 0.35 1'/>
    <geom name='wall_x' type='box' pos='0 2.5 0.5' size='4 0.05 0.5' rgba='0.8 0.78 0.72 1'/>
    <geom name='wall_y' type='box' pos='2.5 0 0.5' size='0.05 4 0.5' rgba='0.72 0.78 0.8 1'/>
    <body name='table' pos='0 0 0.25'>
      <geom name='table_top' type='box' size='0.5 0.5 0.25' group='1' rgba='0.55 0.38 0.24 1'/>
    </body>
    <body name='box_a' pos='-0.3 0.25 0.6'>
      <freejoint/>
      <geom name='box_a_geom' type='box' size='0.08 0.08 0.08' rgba='1 0.2 0.15 1' mass='0.5'/>
    </body>
    <body name='ball_b' pos='0.25 0.2 0.6'>
      <freejoint/>
      <geom name='ball_b_geom' type='sphere' size='0.1' rgba='0.15 0.3 1 1' mass='0.5'/>
    </body>
    <body name='rod_c' pos='0 -0.25 0.54' euler='0 90 0'>
      <freejoint/>
      <geom name='rod_c_geom' type='capsule' size='0.04 0.15' rgba='0.2 1 0.2 1' mass='0.3'/>
    </body>
    <camera name='top' pos='0 0 2.5' xyaxes='1 0 0 0 1 0'/>
    <camera name='overview' pos='0 -2.2 1.6' xyaxes='1 0 0 0 0.6 0.8'/>
  </worldbody>
</mujoco>"""

CAMERAS = ("top", "overview")
TOP_CAMERA_HEIGHT_M = 2.5
DEPTH_TOLERANCE_M = 0.03
# Body name, half height of the top surface above the body origin, and the
# color channel (RGB) that must dominate there once the body has settled.
OBJECTS = (
    ("box_a", 0.08, 0),
    ("ball_b", 0.10, 2),
    ("rod_c", 0.04, 1),
)


def build_backend(model_file: Path, num_envs: int, seed: int) -> unisim.SimBackend:
    """Create an MJWarp backend whose worlds settle into different layouts."""
    backend = unisim.create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(model_file)),
        num_envs=num_envs,
        sim_dt=0.01,
        # Injects a world-frame pose sensor for every named body, which is how
        # a consumer reads the dynamic-body poses the renderer needs.
        body_state_required=True,
    )
    state = backend.get_state_views()
    qpos = state["qpos"].clone()
    generator = torch.Generator().manual_seed(seed)
    for body, _, _ in OBJECTS:
        columns = backend.get_root_state_layout(body).qpos_indices
        jitter = 0.08 * (torch.rand((num_envs, 2), generator=generator) - 0.5)
        qpos[:, columns[0]] += jitter[:, 0].to(qpos.device)
        qpos[:, columns[1]] += jitter[:, 1].to(qpos.device)
    rows = torch.arange(num_envs, device=qpos.device)
    backend.set_state_tensor(rows, qpos, state["qvel"].clone())
    control = torch.zeros((num_envs, backend.num_actuators), dtype=torch.float32, device=qpos.device)
    for _ in range(60):
        backend.step_tensor(control)
    return backend


def render(stack: PerceptionStack) -> Any:
    """Run one hot-path step: publish the pose plane to the renderer, and render."""
    assert stack.renderer is not None
    stack.publish()
    return stack.renderer.render_tensor()


def check_frames(
    frames: torch.Tensor, positions: torch.Tensor, cameras: tuple[unisim.CameraSpec, ...]
) -> list[str]:
    """Return the failures of one frame batch; an empty list means it is sound."""
    failures: list[str] = []
    num_envs, num_cameras, height, width, _ = frames.shape
    top = cameras[[spec.name for spec in cameras].index("top")]
    if frames.dtype != torch.float16:
        failures.append(f"frames have dtype {frames.dtype}, expected float16")
    if not bool(torch.isfinite(frames).all()):
        failures.append("frames contain non-finite values")
    rgb, depth = frames[..., :3].float(), frames[..., 3].float()
    if float(rgb.min()) < 0.0 or float(rgb.max()) > 1.0:
        failures.append(f"RGB leaves [0, 1]: min {float(rgb.min()):.3f} max {float(rgb.max()):.3f}")
    for index in range(num_cameras):
        image = rgb[:, index]
        colors = torch.unique(image[0].reshape(-1, 3), dim=0).shape[0]
        surface = float((depth[:, index] < top.far).float().mean())
        if colors < 8:
            failures.append(f"camera {index}: only {colors} distinct colors in the first world")
        if float(image.std()) < 0.05:
            failures.append(f"camera {index}: RGB is constant (std {float(image.std()):.4f})")
        if surface == 0.0:
            failures.append(f"camera {index}: no pixel shows a surface within {top.far} m")
        print(
            f"    camera {index}: RGB min/mean/max {float(image.min()):.3f}/{float(image.mean()):.3f}/"
            f"{float(image.max()):.3f}, {colors} distinct colors, depth min/mean "
            f"{float(depth[:, index].min()):.3f}/{float(depth[:, index].mean()):.3f} m, "
            f"{surface:.1%} surface pixels"
        )
    difference = float((rgb[0] - rgb[1]).abs().mean())
    if difference < 0.002:
        failures.append(f"worlds 0 and 1 render the same frame (mean difference {difference:.5f})")
    print(f"    worlds differ: mean |frame[0] - frame[1]| = {difference:.4f}")

    # The overhead camera looks straight down, so the top point of each settled
    # object has an analytic pixel and depth. All worlds are checked at once.
    index = cameras.index(top)
    focal = 0.5 * height / np.tan(np.deg2rad(top.fov_y) / 2.0)
    worlds = torch.arange(num_envs, device=frames.device)
    for body_index, (body, half_height, channel) in enumerate(OBJECTS):
        x, y, z = positions[:, body_index].unbind(dim=1)
        expected = TOP_CAMERA_HEIGHT_M - (z + half_height)
        column = torch.round(0.5 * width + focal * x / expected - 0.5).long().clamp(0, width - 1)
        row = torch.round(0.5 * height - focal * y / expected - 0.5).long().clamp(0, height - 1)
        depth_error = float((depth[worlds, index, row, column] - expected).abs().max())
        color = rgb[worlds, index, row, column]
        dominant = bool((color[:, channel] >= color.amax(dim=1) - 0.02).all())
        print(
            f"    {body}: max |rendered - tracked| depth {depth_error:.4f} m at the predicted "
            f"pixel, own color dominant: {dominant}"
        )
        if depth_error > DEPTH_TOLERANCE_M:
            failures.append(f"{body}: depth differs from the tracked pose by up to {depth_error:.3f} m")
        if not dominant:
            failures.append(f"{body}: the pixel at the tracked pose does not show its own color")
    return failures


def seconds_per_call(action: Callable[[], Any], iterations: int) -> float:
    """Time a device-side action after warm-up, synchronizing only at the ends."""
    torch.cuda.synchronize()
    for _ in range(10):
        action()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        action()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iterations


def main() -> int:
    parser = argparse.ArgumentParser(description="UniSim MJWarp batch-render smoke test")
    parser.add_argument("--worlds", type=int, nargs="+", default=[256, 1024])
    parser.add_argument("--size", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cameras", nargs="+", default=list(CAMERAS), help="scene cameras to bind")
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    if "top" not in arguments.cameras:
        parser.error("--cameras must include 'top', which the pose check looks through")

    directory = Path(tempfile.mkdtemp(prefix="uniraster_mjwarp_render_smoke_"))
    model_file = directory / "scene.xml"
    model_file.write_text(SCENE)

    print(f"uniraster {uniraster.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    unisim.assert_batch_renderer_conformance(
        uniraster.create_batch_renderer(num_envs=2, num_cameras=2, width=32, height=32)
    )
    print("unisim.assert_batch_renderer_conformance: passed")

    failed = False
    for num_envs in arguments.worlds:
        backend = build_backend(model_file, num_envs, seed=num_envs)
        try:
            unisim.require_perception_support(
                backend.get_perception_capabilities(), "body_pose", "render_scene"
            )
            control = torch.zeros((num_envs, backend.num_actuators), dtype=torch.float32, device="cuda")
            for size in arguments.size:
                cameras = backend.get_render_cameras(arguments.cameras, width=size, height=size)
                torch.cuda.reset_peak_memory_stats()

                def factory(scene: Any, size: int = size) -> Any:
                    return uniraster.create_batch_renderer(
                        num_envs=num_envs,
                        num_cameras=len(cameras),
                        width=size,
                        height=size,
                        device=arguments.device,
                    )

                stack = PerceptionStack(backend, renderer=factory, device=arguments.device)
                try:
                    assert stack.renderer is not None
                    stack.renderer.bind_cameras(cameras)

                    def step() -> None:
                        render(stack)

                    def step_with_physics() -> None:
                        backend.step_tensor(control)
                        render(stack)

                    step()
                    frames = render(stack).rgbd.clone()
                    # The pose plane is the latest completed physics boundary.
                    positions = stack.publish().pos_w.clone()
                    print(
                        f"  {num_envs} worlds x {len(cameras)} cameras x {size}x{size}: "
                        f"{tuple(frames.shape)} {frames.dtype} {frames.device}; pose plane "
                        f"{stack.poses.transfer.value}, {stack.poses.transfer_stats}"
                    )
                    failures = check_frames(frames, positions, cameras)
                    render_seconds = seconds_per_call(step, arguments.iters)
                    physics_seconds = seconds_per_call(step_with_physics, arguments.iters)
                    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
                    print(
                        f"    render {1e3 * render_seconds:.2f} ms/batch = "
                        f"{num_envs * len(cameras) / render_seconds:,.0f} frames/s "
                        f"({num_envs / render_seconds:,.0f} worlds/s); with a physics step "
                        f"{1e3 * physics_seconds:.2f} ms/batch = "
                        f"{num_envs / physics_seconds:,.0f} steps/s; peak torch memory "
                        f"{peak_gib:.2f} GiB"
                    )
                    for failure in failures:
                        failed = True
                        print(f"    FAIL: {failure}")
                    if not failures:
                        print("    checks: passed")
                finally:
                    stack.close()
        finally:
            backend.close()
    print("RESULT:", "FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
