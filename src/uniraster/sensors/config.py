# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Camera configuration and shared sensor data structures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .visual_dr import VisualDRCfg


@dataclass
class SplitSpaceCameraCfg:
    """OpenGL camera configuration."""

    capsule_path: str | Path
    width: int = 128
    height: int = 128
    fov_deg: float = 78.0
    offset_pos: tuple[float, float, float] = (0.28, 0.0, 0.12)
    offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    max_depth_m: float = 25.0
    exposure_scale: float = 0.98
    contact_shadow: bool = False
    cams_per_world: int = 1
    max_scratch_cams: int = 8192
    visual_dr: VisualDRCfg | None = None

    @classmethod
    def from_pinhole_params(
        cls,
        capsule_path: str | Path,
        width: int,
        height: int,
        focal_length: float,
        horizontal_aperture: float,
        offset_pos: tuple[float, float, float],
        offset_quat_wxyz: tuple[float, float, float, float],
        cams_per_world: int = 1,
    ) -> SplitSpaceCameraCfg:
        hfov_deg = (
            2.0
            * math.atan(0.5 * float(horizontal_aperture) / max(float(focal_length), 1e-6))
            * (180.0 / math.pi)
        )
        return cls(
            capsule_path=capsule_path,
            width=width,
            height=height,
            fov_deg=hfov_deg,
            offset_pos=offset_pos,
            offset_quat_wxyz=offset_quat_wxyz,
            cams_per_world=cams_per_world,
        )


@dataclass
class CameraDataCompat:
    output: dict[str, torch.Tensor]
    pos_w: torch.Tensor
    quat_w: torch.Tensor
    fov_deg: torch.Tensor | None = None
    focal_px: torch.Tensor | None = None
    principal_point_px: torch.Tensor | None = None
    intrinsic_matrices: torch.Tensor | None = None
