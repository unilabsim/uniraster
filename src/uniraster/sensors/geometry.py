# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Dynamic articulated mesh construction for SplitSpace sensors."""

from __future__ import annotations

import numpy as np


class DynamicMeshRegistry:
    """Holds triangle meshes for robot links and movable objects in right-handed meters."""

    def __init__(self) -> None:
        self._v_pos: list[np.ndarray] = []
        self._v_nrm: list[np.ndarray] = []
        self._v_col: list[np.ndarray] = []
        self._v_link: list[np.ndarray] = []
        self._tris: list[np.ndarray] = []
        self._v_offset: int = 0
        self.num_links: int = 0
        self.link_names: list[str] = []

    def add_link_mesh(
        self,
        verts_m: np.ndarray,
        tris: np.ndarray,
        color_rgb: tuple[float, float, float] = (0.82, 0.84, 0.88),
        roughness: float = 0.40,
        vertex_colors_rgb: np.ndarray | None = None,
        vertex_normals_m: np.ndarray | None = None,
        vertex_roughness: np.ndarray | None = None,
        name: str | None = None,
    ) -> int:
        v_m = np.asarray(verts_m, dtype=np.float32).reshape(-1, 3)
        f_i = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        if len(v_m) == 0 or len(f_i) == 0:
            return self.add_box_link((0.001, 0.001, 0.001), color_rgb=color_rgb, name=name)

        v_lh = np.empty_like(v_m)
        v_lh[:, 0] = v_m[:, 0] * 100.0
        v_lh[:, 1] = -v_m[:, 1] * 100.0
        v_lh[:, 2] = v_m[:, 2] * 100.0
        f_lh = f_i[:, [0, 2, 1]].copy()

        p0, p1, p2 = v_lh[f_lh[:, 0]], v_lh[f_lh[:, 1]], v_lh[f_lh[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        auto_nrm = np.zeros_like(v_lh)
        np.add.at(auto_nrm, f_lh[:, 0], fn)
        np.add.at(auto_nrm, f_lh[:, 1], fn)
        np.add.at(auto_nrm, f_lh[:, 2], fn)
        auto_nrm /= np.maximum(np.linalg.norm(auto_nrm, axis=1, keepdims=True), 1e-8)

        if vertex_normals_m is not None and len(vertex_normals_m) == len(v_m):
            nm = np.asarray(vertex_normals_m, dtype=np.float32).reshape(len(v_m), 3)
            nrm = np.stack([nm[:, 0], -nm[:, 1], nm[:, 2]], axis=-1)
            n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
            bad = n_len[:, 0] < 1e-6
            nrm = nrm / np.maximum(n_len, 1e-8)
            if np.any(bad):
                nrm[bad] = auto_nrm[bad]
        else:
            nrm = auto_nrm

        if vertex_roughness is not None and len(vertex_roughness) == len(v_lh):
            vr = np.asarray(vertex_roughness, dtype=np.float32).reshape(len(v_lh), 1)
        else:
            vr = np.full((len(v_lh), 1), float(roughness), dtype=np.float32)

        if vertex_colors_rgb is not None:
            vc = np.asarray(vertex_colors_rgb, dtype=np.float32).reshape(len(v_lh), 3)
        else:
            vc = np.tile(np.array(color_rgb, dtype=np.float32), (len(v_lh), 1))
        col = np.concatenate([vc, vr], axis=1)

        lid = self.num_links
        self._v_pos.append(v_lh)
        self._v_nrm.append(nrm)
        self._v_col.append(col)
        self._v_link.append(np.full((len(v_lh),), lid, dtype=np.int32))
        self._tris.append(f_lh + self._v_offset)
        self._v_offset += len(v_lh)
        self.num_links += 1
        self.link_names.append(name or f"link_{lid}")
        return lid

    def add_box_link(
        self,
        size_xyz_m: tuple[float, float, float],
        color_rgb: tuple[float, float, float] = (0.85, 0.38, 0.15),
        roughness: float = 0.42,
        name: str | None = None,
    ) -> int:
        hx, hy, hz = 0.5 * size_xyz_m[0], 0.5 * size_xyz_m[1], 0.5 * size_xyz_m[2]
        verts = np.array(
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ],
            dtype=np.float32,
        )
        tris = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [1, 2, 6],
                [1, 6, 5],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int32,
        )
        return self.add_link_mesh(verts, tris, color_rgb=color_rgb, roughness=roughness, name=name)

    def add_cylinder_link(
        self,
        radius_m: float,
        height_m: float,
        segs: int = 20,
        color_rgb: tuple[float, float, float] = (0.72, 0.74, 0.78),
        roughness: float = 0.32,
        name: str | None = None,
    ) -> int:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        hz = 0.5 * height_m
        vb = np.stack([radius_m * ca, radius_m * sa, np.full(segs, -hz)], axis=1)
        vt = np.stack([radius_m * ca, radius_m * sa, np.full(segs, hz)], axis=1)
        verts = np.concatenate([vb, vt, [[0.0, 0.0, -hz]], [[0.0, 0.0, hz]]], axis=0).astype(np.float32)
        cb, ct = 2 * segs, 2 * segs + 1
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[i, j, segs + j], [i, segs + j, segs + i], [cb, j, i], [ct, segs + i, segs + j]])
        return self.add_link_mesh(
            verts,
            np.asarray(tris, dtype=np.int32),
            color_rgb=color_rgb,
            roughness=roughness,
            name=name,
        )

    def add_procedural_tabletop(
        self,
        size_xy_m: tuple[float, float] = (1.20, 1.40),
        thickness_m: float = 0.04,
        z_top_m: float = 0.0,
        color_rgb: tuple[float, float, float] = (0.76, 0.60, 0.42),
        name: str = "procedural_tabletop",
    ) -> int:
        """Add a world-space procedural tabletop whose material can be randomized per world."""
        hx, hy = 0.5 * float(size_xy_m[0]), 0.5 * float(size_xy_m[1])
        z0, z1 = float(z_top_m) - float(thickness_m), float(z_top_m)
        verts = np.array(
            [
                [-hx, -hy, z0],
                [hx, -hy, z0],
                [hx, hy, z0],
                [-hx, hy, z0],
                [-hx, -hy, z1],
                [hx, -hy, z1],
                [hx, hy, z1],
                [-hx, hy, z1],
            ],
            dtype=np.float32,
        )
        tris = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [1, 2, 6],
                [1, 6, 5],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int32,
        )
        return self.add_link_mesh(verts, tris, color_rgb=color_rgb, roughness=-2.0, name=name)

    def build_dict(self) -> dict[str, np.ndarray | int]:
        if self.num_links == 0:
            self.add_box_link((0.01, 0.01, 0.01), name="_dummy_hidden")
        return {
            "num_links": self.num_links,
            "num_verts": int(self._v_offset),
            "num_tris": int(sum(len(t) for t in self._tris)),
            "v_pos": np.concatenate(self._v_pos, axis=0).astype(np.float32),
            "v_nrm": np.concatenate(self._v_nrm, axis=0).astype(np.float32),
            "v_col": np.concatenate(self._v_col, axis=0).astype(np.float32),
            "v_link": np.concatenate(self._v_link, axis=0).astype(np.int32),
            "tris": np.concatenate(self._tris, axis=0).astype(np.int32),
        }
