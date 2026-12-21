#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""50,000-Ray Exact-EDT 3D-ESDF Swept-Segment Collision Equivalence & Latency Audit."""

from __future__ import annotations

import time

import numpy as np
import torch

from uniraster import ESDFCollider


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Analytic ground-truth obstacle sphere at (0.0, 0.0, 1.0) with radius R_obs = 0.80 m
    nx, ny, nz = 96, 96, 64
    bounds = np.array([-4.0, 4.0, -4.0, 4.0, -1.0, 3.0], dtype=np.float32)
    gx, gy, gz = np.meshgrid(
        np.linspace(bounds[0], bounds[1], nx, dtype=np.float32),
        np.linspace(bounds[2], bounds[3], ny, dtype=np.float32),
        np.linspace(bounds[4], bounds[5], nz, dtype=np.float32),
        indexing="ij",
    )
    r_obs = 0.80
    esdf_m = np.sqrt((gx - 0.0) ** 2 + (gy - 0.0) ** 2 + (gz - 1.0) ** 2) - r_obs

    collider = ESDFCollider(esdf_m=esdf_m, bounds_m=bounds, device=dev)

    torch.manual_seed(42)
    n_rays = 50_000
    p_start = (torch.rand((n_rays, 3), device=dev) - 0.5) * torch.tensor([6.0, 6.0, 2.5], device=dev)
    p_start[:, 2] += 1.0
    delta = (torch.rand((n_rays, 3), device=dev) - 0.5) * 0.9
    p_end = p_start + delta
    agent_rad = 0.25

    # Analytical segment-to-sphere closest distance ground truth
    center = torch.tensor([[0.0, 0.0, 1.0]], device=dev)
    ab = p_end - p_start
    t_proj = ((center - p_start) * ab).sum(dim=-1) / (ab * ab).sum(dim=-1).clamp_min(1e-8)
    t_clamped = t_proj.clamp(0.0, 1.0).unsqueeze(-1)
    closest = p_start + t_clamped * ab
    gt_min_clr = torch.linalg.norm(closest - center, dim=-1) - r_obs
    gt_hit = gt_min_clr <= agent_rad

    if dev.type == "cuda":
        for _ in range(5):
            collider.check_swept_segment_collision(p_start, p_end, agent_radius_m=agent_rad, num_substeps=12)
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    esdf_hit, esdf_clr = collider.check_swept_segment_collision(
        p_start, p_end, agent_radius_m=agent_rad, num_substeps=12
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    agreement = float((esdf_hit == gt_hit).float().mean()) * 100.0
    mae_cm = float((esdf_clr - gt_min_clr).abs().mean()) * 100.0
    print(
        f"[UniRaster 3D-ESDF Audit] {n_rays:,} swept rays on {dev} -> "
        f"Agreement={agreement:.2f}% | Clearance MAE={mae_cm:.2f} cm | Latency={dt_ms:.2f} ms"
    )


if __name__ == "__main__":
    main()
