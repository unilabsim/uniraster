# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Standardized UniRaster Scene Capsule (`.npz`) Loader, Validator & Footprint Inspector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CapsuleSummary:
    path: str
    num_probes: int
    face_res: int
    has_esdf: bool
    esdf_shape: tuple[int, ...] | None
    esdf_bounds_m: list[float] | None
    vram_footprint_mib: float


class SceneCapsule:
    """Represents a baked 360-degree Spherical RGB-D Light-Field + Exact-EDT 3D-ESDF Scene Capsule.

    Standard `.npz` keys:
      - `probes_pos_m` (`[P, 3]` float32 right-handed meters) or `probes_pos_cm` (`[P, 3]` left-handed cm)
      - `probes_rgb_u8` (`[P, 6, S, S, 3]` uint8 sRGB 6-face 90-degree cubemaps)
      - `probes_rad_cm` (`[P, 6, S, S]` float32 Euclidean radial depth in cm)
      - `esdf_m` (optional `[Nx, Ny, Nz]` float32 Exact-EDT obstacle clearance in meters)
      - `esdf_bounds_m` (optional `[xmin, xmax, ymin, ymax, zmin, zmax]` float32 meters)
    """

    def __init__(
        self,
        probes_pos_m: np.ndarray,
        probes_rgb_u8: np.ndarray,
        probes_rad_cm: np.ndarray,
        esdf_m: np.ndarray | None = None,
        esdf_bounds_m: np.ndarray | None = None,
        source_path: str | Path | None = None,
    ) -> None:
        self.probes_pos_m = np.asarray(probes_pos_m, dtype=np.float32).reshape(-1, 3)
        self.probes_rgb_u8 = np.asarray(probes_rgb_u8, dtype=np.uint8)
        self.probes_rad_cm = np.asarray(probes_rad_cm, dtype=np.float32)
        self.esdf_m = np.asarray(esdf_m, dtype=np.float32) if esdf_m is not None else None
        self.esdf_bounds_m = (
            np.asarray(esdf_bounds_m, dtype=np.float32).reshape(6) if esdf_bounds_m is not None else None
        )
        self.source_path = str(source_path) if source_path is not None else "<in-memory>"
        self.validate()

    def validate(self) -> None:
        p_cnt = len(self.probes_pos_m)
        if p_cnt < 1:
            raise ValueError("SceneCapsule requires at least P >= 1 spherical probe.")
        if (
            self.probes_rgb_u8.ndim != 5
            or self.probes_rgb_u8.shape[0] != p_cnt
            or self.probes_rgb_u8.shape[1] != 6
            or self.probes_rgb_u8.shape[4] != 3
        ):
            raise ValueError(
                f"Invalid probes_rgb_u8 shape {self.probes_rgb_u8.shape}; expected (P, 6, S, S, 3)."
            )
        s_res = self.probes_rgb_u8.shape[2]
        if self.probes_rgb_u8.shape[3] != s_res:
            raise ValueError("Cubemap faces must be square (S x S).")
        if self.probes_rad_cm.shape != (p_cnt, 6, s_res, s_res):
            raise ValueError(
                f"Invalid probes_rad_cm shape {self.probes_rad_cm.shape}; expected {(p_cnt, 6, s_res, s_res)}."
            )
        if (self.esdf_m is None) != (self.esdf_bounds_m is None):
            raise ValueError("esdf_m and esdf_bounds_m must either both be present or both be None.")

    @classmethod
    def load(cls, path: str | Path) -> "SceneCapsule":
        p = Path(path)
        data = np.load(p, allow_pickle=False)
        if "probes_pos_m" in data.files:
            pos_m = data["probes_pos_m"].astype(np.float32)
        elif "probes_pos_cm" in data.files:
            pcm = data["probes_pos_cm"].astype(np.float32)
            pos_m = np.stack([pcm[:, 0] * 0.01, -pcm[:, 1] * 0.01, pcm[:, 2] * 0.01], axis=-1)
        else:
            raise KeyError(f"Capsule {p} missing probes_pos_m / probes_pos_cm.")

        rgb = data["probes_rgb_u8"].astype(np.uint8)
        rad_cm = (
            data["probes_rad_cm"].astype(np.float32)
            if "probes_rad_cm" in data.files
            else data["probes_rad_m"].astype(np.float32) * 100.0
        )
        esdf_m = data["esdf_m"].astype(np.float32) if "esdf_m" in data.files else None
        bounds = data["esdf_bounds_m"].astype(np.float32) if "esdf_bounds_m" in data.files else None
        return cls(pos_m, rgb, rad_cm, esdf_m=esdf_m, esdf_bounds_m=bounds, source_path=p)

    def save(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "probes_pos_m": self.probes_pos_m,
            "probes_rgb_u8": self.probes_rgb_u8,
            "probes_rad_cm": self.probes_rad_cm,
        }
        if self.esdf_m is not None and self.esdf_bounds_m is not None:
            payload["esdf_m"] = self.esdf_m
            payload["esdf_bounds_m"] = self.esdf_bounds_m
        np.savez_compressed(p, **payload)
        self.source_path = str(p)
        return p

    def summary(self) -> CapsuleSummary:
        nbytes = (
            self.probes_pos_m.nbytes
            + self.probes_rgb_u8.nbytes
            + self.probes_rad_cm.nbytes
            + (self.esdf_m.nbytes if self.esdf_m is not None else 0)
        )
        return CapsuleSummary(
            path=self.source_path,
            num_probes=int(self.probes_pos_m.shape[0]),
            face_res=int(self.probes_rgb_u8.shape[2]),
            has_esdf=self.esdf_m is not None,
            esdf_shape=tuple(self.esdf_m.shape) if self.esdf_m is not None else None,
            esdf_bounds_m=[round(float(x), 3) for x in self.esdf_bounds_m]
            if self.esdf_bounds_m is not None
            else None,
            vram_footprint_mib=round(nbytes / (1024**2), 2),
        )
