# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPU Exact-EDT 3D Euclidean Signed Distance Field (3D-ESDF) Query & Swept-Ray Collision Operator."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class ESDFCollider:
    """Zero-graphics-context GPU 3D-ESDF collision, clearance, gradient, and swept-ray query module.

    Operates directly on the precomputed `esdf_m` (`[Nx, Ny, Nz]` float32 meters) and
    `esdf_bounds_m` (`[xmin, xmax, ymin, ymax, zmin, zmax]`) stored inside a UniRaster Scene Capsule.
    """

    def __init__(
        self,
        esdf_m: np.ndarray | torch.Tensor,
        bounds_m: np.ndarray | torch.Tensor,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.dev = torch.device(device)
        if isinstance(esdf_m, np.ndarray):
            grid_t = torch.from_numpy(esdf_m.astype(np.float32))
        else:
            grid_t = esdf_m.detach().to(torch.float32)

        if grid_t.ndim == 3:
            # F.grid_sample expects [1, 1, D(Z), H(Y), W(X)] for normalized (x, y, z) coordinates
            self.grid = grid_t.permute(2, 1, 0).unsqueeze(0).unsqueeze(0).to(self.dev).contiguous()
        elif grid_t.ndim == 5:
            self.grid = grid_t.to(self.dev).contiguous()
        else:
            raise ValueError(
                f"Expected 3D [Nx, Ny, Nz] or 5D [1, 1, Nz, Ny, Nx] ESDF grid, got {tuple(grid_t.shape)}"
            )

        b = torch.as_tensor(bounds_m, dtype=torch.float32, device=self.dev).reshape(6)
        self.bmin = torch.stack([b[0], b[2], b[4]])
        self.bmax = torch.stack([b[1], b[3], b[5]])
        self.span = (self.bmax - self.bmin).clamp_min(1e-5)

    def query_clearance_m(
        self,
        points_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Trilinearly queries Euclidean obstacle clearance (meters) for `[..., 3]` query points."""
        orig_shape = points_w.shape[:-1]
        pts = points_w
        if env_origins is not None:
            if points_w.ndim == 3 and env_origins.ndim == 2:
                pts = points_w - env_origins.unsqueeze(1)
            else:
                pts = points_w - env_origins
        pts_flat = pts.reshape(1, 1, 1, -1, 3)
        norm_xyz = 2.0 * (pts_flat - self.bmin) / self.span - 1.0
        sampled = F.grid_sample(
            self.grid,
            norm_xyz,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.reshape(orig_shape)

    def query_gradient(
        self,
        points_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        eps_m: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(clearance_m [...], unit_repulsive_normal [..., 3])` via central finite differences."""
        clr = self.query_clearance_m(points_w, env_origins=env_origins)
        grads = []
        for axis in range(3):
            delta = torch.zeros_like(points_w)
            delta[..., axis] = eps_m
            cp = self.query_clearance_m(points_w + delta, env_origins=env_origins)
            cm = self.query_clearance_m(points_w - delta, env_origins=env_origins)
            grads.append((cp - cm) / (2.0 * eps_m))
        g_vec = torch.stack(grads, dim=-1)
        g_unit = F.normalize(g_vec, dim=-1, eps=1e-6)
        return clr, g_unit

    def check_swept_segment_collision(
        self,
        p_start_w: torch.Tensor,
        p_end_w: torch.Tensor,
        agent_radius_m: float = 0.25,
        num_substeps: int = 8,
        env_origins: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Checks continuous swept sphere-segment collision between `p_start_w` and `p_end_w` (`[N, 3]`).

        Prevents high-speed tunneling across thin walls, railings, or branches.
        Returns `(collided_mask [N] bool, min_clearance_along_segment_m [N] float32)`.
        """
        alphas = torch.linspace(0.0, 1.0, steps=max(2, int(num_substeps)), device=self.dev)
        # [N, S, 3]
        seg_pts = p_start_w.unsqueeze(1) * (1.0 - alphas.view(1, -1, 1)) + p_end_w.unsqueeze(1) * alphas.view(
            1, -1, 1
        )
        clr = self.query_clearance_m(seg_pts, env_origins=env_origins)
        min_clr = clr.min(dim=1).values
        collided = min_clr <= float(agent_radius_m)
        return collided, min_clr
