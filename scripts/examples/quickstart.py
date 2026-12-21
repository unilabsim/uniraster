#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""30-Second Standalone UniRaster Quickstart (Zero External Assets or Graphics Drivers Required).

Bakes a 16-probe 360-deg RGB-D + Exact-EDT 3D-ESDF arena capsule directly on your CUDA GPU,
attaches 2 dynamic articulated bodies, renders batched FP16 RGB-D observations, queries
3D-ESDF obstacle clearances, and sweeps single-GPU throughput up to 4,096 parallel envs.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch

from uniraster import (
    DynamicMeshRegistry,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    build_demo_arena_capsule,
)


def main() -> None:
    dev = torch.device("cuda:0")
    cap_ver = torch.cuda.get_device_capability(dev)
    print(f"[UniRaster] Active GPU: {torch.cuda.get_device_name(dev)} (sm_{cap_ver[0]}{cap_ver[1]})")

    cap_path = Path(tempfile.gettempdir()) / "uniraster_demo_arena.npz"
    t0 = time.perf_counter()
    build_demo_arena_capsule(cap_path, device=dev)
    print(
        f"[1/3] Baked 360-deg RGB-D + 3D-ESDF Scene Capsule in {time.perf_counter() - t0:.2f}s -> {cap_path}"
    )

    dyn_reg = DynamicMeshRegistry()
    dyn_reg.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.95, 0.48, 0.12), name="target_cube")
    dyn_reg.add_box_link((0.55, 0.32, 0.28), color_rgb=(0.15, 0.75, 0.85), name="peer_quadruped")

    cfg = SplitSpaceCameraCfg(
        capsule_path=cap_path,
        width=128,
        height=128,
        fov_deg=78.0,
        offset_pos=(0.28, 0.0, 0.12),
    )

    cam4 = SplitSpaceSensor(cfg, num_envs=4, device=dev, dynamic_meshes=dyn_reg)
    base_pos = torch.tensor(
        [
            [-1.2, 0.0, 0.38],
            [-0.5, 1.2, 0.42],
            [0.2, -0.8, 0.38],
            [-1.0, 2.6, 0.55],
        ],
        dtype=torch.float32,
        device=dev,
    )
    yaws = torch.tensor([0.0, -0.35, 0.30, 0.15], dtype=torch.float32, device=dev)
    base_quat = torch.stack(
        [torch.cos(0.5 * yaws), torch.zeros_like(yaws), torch.zeros_like(yaws), torch.sin(0.5 * yaws)], dim=-1
    )

    dyn_states = torch.zeros((4, 2, 7), dtype=torch.float32, device=dev)
    dyn_states[:, 0, :3] = torch.tensor([1.1, 0.2, 0.18], device=dev)
    dyn_states[:, 0, 3] = 1.0
    dyn_states[:, 1, :3] = torch.tensor([1.6, -0.45, 0.28], device=dev)
    dyn_states[:, 1, 3] = 1.0

    rgbd = cam4.render_from_isaac_states(base_pos, base_quat, dynamic_link_states_w=dyn_states)
    clr_m = cam4.query_esdf_clearance_m(base_pos)
    print(
        f"[2/3] Rendered RGB-D tensor: shape={tuple(rgbd.shape)}, dtype={rgbd.dtype}, ESDF={clr_m.cpu().numpy().round(2)}m"
    )

    print("[3/3] Single-GPU Pure-CUDA SplitSpace Throughput Sweep (128x128 RGB-D):")
    for n_envs in (64, 256, 1024, 4096):
        cam = SplitSpaceSensor(cfg, num_envs=n_envs, device=dev, dynamic_meshes=dyn_reg)
        p = torch.zeros((n_envs, 3), dtype=torch.float32, device=dev)
        p[:, 2] = 0.42
        q = torch.zeros((n_envs, 4), dtype=torch.float32, device=dev)
        q[:, 0] = 1.0
        ds = dyn_states[:1].expand(n_envs, -1, -1).contiguous()
        for _ in range(10):
            cam.render_from_isaac_states(p, q, dynamic_link_states_w=ds)
        torch.cuda.synchronize(dev)
        t_b = time.perf_counter()
        iters = 80
        for _ in range(iters):
            cam.render_from_isaac_states(p, q, dynamic_link_states_w=ds)
        torch.cuda.synchronize(dev)
        fps = (n_envs * iters) / (time.perf_counter() - t_b)
        vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(f"      num_envs={n_envs:4d} -> {fps:10,.1f} FPS/GPU  (Peak VRAM: {vram_gib:.2f} GiB)")


if __name__ == "__main__":
    main()
