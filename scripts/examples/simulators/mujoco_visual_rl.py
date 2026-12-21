#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""MuJoCo (`mujoco>=3.1`) + Pure-CUDA SplitSpace Batched Visual RL Example (Zero OpenGL/EGL Needed).

Uses the demo-only bridge in `scripts/examples/mujoco_demo.py`. Run from the repository root:
    uv run python -m scripts.examples.simulators.mujoco_visual_rl
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco
from uniraster import build_demo_arena_capsule

SIMPLE_ARM_MJCF = """
<mujoco model="uniraster_arm_demo">
  <worldbody>
    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.12 0.05" rgba="0.25 0.27 0.30 1"/>
      <body name="upper_arm" pos="0 0 0.08">
        <joint name="shoulder_yaw" type="hinge" axis="0 0 1"/>
        <geom type="capsule" size="0.045 0.22" pos="0 0 0.22" rgba="0.82 0.84 0.88 1"/>
        <body name="forearm" pos="0 0 0.44">
          <joint name="elbow_pitch" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.038 0.18" pos="0.18 0 0" euler="0 90 0" rgba="0.18 0.55 0.86 1"/>
          <body name="wrist_mount" pos="0.36 0 0">
            <geom type="box" size="0.04 0.06 0.03" rgba="0.12 0.13 0.15 1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="target_object" pos="0.65 0.15 0.08">
      <freejoint/>
      <geom type="box" size="0.06 0.06 0.06" rgba="0.92 0.35 0.12 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def main() -> None:
    import mujoco

    num_envs = 256
    mj_model = mujoco.MjModel.from_xml_string(SIMPLE_ARM_MJCF)
    mj_datas = [mujoco.MjData(mj_model) for _ in range(num_envs)]

    for i, d in enumerate(mj_datas):
        d.qpos[0] = 0.4 * np.sin(i * 0.1)
        d.qpos[1] = 0.25 * np.cos(i * 0.1)
        mujoco.mj_forward(mj_model, d)

    cap_path = Path(tempfile.gettempdir()) / "uniraster_mujoco_arena.npz"
    build_demo_arena_capsule(cap_path, device="cuda:0", face_res=160)

    bridge = attach_uniraster_to_mujoco(
        mj_model,
        capsule_path=cap_path,
        num_envs=num_envs,
        width=128,
        height=128,
        mount_body_name="wrist_mount",
        offset_pos=(0.05, 0.0, 0.04),
    )

    for _ in range(5):
        rgbd = bridge.render_mjdata_batch(mj_datas)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(50):
        rgbd = bridge.render_mjdata_batch(mj_datas)
    torch.cuda.synchronize()
    fps = (num_envs * 50) / (time.perf_counter() - t0)
    print(
        f"[UniRaster x MuJoCo] Rendered {tuple(rgbd.shape)} ({rgbd.dtype}) at {fps:,.1f} visual FPS (0 EGL contexts)!"
    )


if __name__ == "__main__":
    main()
