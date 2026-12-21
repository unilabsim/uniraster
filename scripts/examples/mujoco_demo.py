# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Demo-only MuJoCo (`mujoco>=3.1`) CPU/Metal and MJX/CUDA SplitSpace RGB-D bridge.

This is the sensor-level path for a bare MuJoCo or MJX loop. For a simulator that
runs as a UniSim backend, prefer the contract path of
``unisim_mjwarp_render_smoke.py``: UniSim projects the scene and the body-pose
plane, and ``unisim.perception.PerceptionStack`` binds the renderer without reading
``mjModel`` or ``mjData`` (docs/adapters.md).

The `uniraster` package is simulator-agnostic and takes link poses as tensors; this
examples-only helper is not exported by the package. It extracts articulated robot links
and dynamic object geoms directly from `mjModel`. On macOS, `device="metal"` (or the
default `device="auto"`) keeps MuJoCo physics on CPU and renders `mjData.xpos / mjData.xquat`
with native Metal compute. CUDA remains available for MuJoCo/MJX on NVIDIA systems.
No EGL/OSMesa/OpenGL context is used.
"""

from __future__ import annotations

import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uniraster.sensors import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _uv_sphere_mesh(radius: float, rings: int = 10, sectors: int = 16) -> tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            verts.append([radius * sp * math.cos(theta), radius * sp * math.sin(theta), radius * cp])
    verts.append([0.0, 0.0, -radius])
    bot = len(verts) - 1
    tris = []
    for s in range(sectors):
        ns = (s + 1) % sectors
        tris.append([0, 1 + s, 1 + ns])
    for r in range(rings - 2):
        b0 = 1 + r * sectors
        b1 = 1 + (r + 1) * sectors
        for s in range(sectors):
            ns = (s + 1) % sectors
            tris.extend([[b0 + s, b1 + s, b1 + ns], [b0 + s, b1 + ns, b0 + ns]])
    b_last = 1 + (rings - 2) * sectors
    for s in range(sectors):
        ns = (s + 1) % sectors
        tris.append([bot, b_last + ns, b_last + s])
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)


def extract_mujoco_dynamic_meshes(
    mj_model: Any,
    body_ids: list[int] | None = None,
    include_visual_groups: tuple[int, ...] = (0, 1, 2),
) -> tuple[DynamicMeshRegistry, list[int]]:
    """Extracts visual/collision geoms per dynamic MuJoCo body (`1..nbody-1`) into a `DynamicMeshRegistry`."""
    import mujoco

    if body_ids is None:
        body_ids = list(range(1, int(mj_model.nbody)))

    reg = DynamicMeshRegistry()
    kept_body_ids: list[int] = []

    for bid in body_ids:
        bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"mj_body_{bid}"
        v_parts: list[np.ndarray] = []
        f_parts: list[np.ndarray] = []
        c_parts: list[np.ndarray] = []
        v_off = 0

        g_adr = int(mj_model.body_geomadr[bid])
        g_num = int(mj_model.body_geomnum[bid])
        for gi in range(g_adr, g_adr + g_num):
            grp = int(mj_model.geom_group[gi])
            if grp not in include_visual_groups:
                continue
            rgba = mj_model.geom_rgba[gi]
            if float(rgba[3]) < 0.05:
                continue

            gtype = int(mj_model.geom_type[gi])
            gsize = mj_model.geom_size[gi]
            gpos = np.asarray(mj_model.geom_pos[gi], dtype=np.float32)
            grot = _quat_wxyz_to_rotmat(mj_model.geom_quat[gi])

            gv, gf = None, None
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                hx, hy, hz = float(gsize[0]), float(gsize[1]), float(gsize[2])
                gv = np.array(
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
                gf = np.array(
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
            elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                rad, hh = float(gsize[0]), float(gsize[1])
                segs = 18
                ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
                ca, sa = np.cos(ang), np.sin(ang)
                vb = np.stack([rad * ca, rad * sa, np.full(segs, -hh)], axis=1)
                vt = np.stack([rad * ca, rad * sa, np.full(segs, hh)], axis=1)
                gv = np.concatenate([vb, vt, [[0.0, 0.0, -hh]], [[0.0, 0.0, hh]]], axis=0).astype(np.float32)
                cb, ct = 2 * segs, 2 * segs + 1
                tris = []
                for i in range(segs):
                    j = (i + 1) % segs
                    tris.extend(
                        [[i, j, segs + j], [i, segs + j, segs + i], [cb, j, i], [ct, segs + i, segs + j]]
                    )
                gf = np.asarray(tris, dtype=np.int32)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                gv, gf = _uv_sphere_mesh(float(gsize[0]))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(mj_model.geom_dataid[gi])
                if mid >= 0:
                    v_adr = int(mj_model.mesh_vertadr[mid])
                    v_num = int(mj_model.mesh_vertnum[mid])
                    f_adr = int(mj_model.mesh_faceadr[mid])
                    f_num = int(mj_model.mesh_facenum[mid])
                    gv = np.asarray(mj_model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float32).copy()
                    gf = np.asarray(mj_model.mesh_face[f_adr : f_adr + f_num], dtype=np.int32).copy()

            if gv is not None and gf is not None and len(gv) > 0 and len(gf) > 0:
                gv_body = gv @ grot.T + gpos
                lin_c = np.power(np.clip(np.asarray(rgba[:3], dtype=np.float32), 0.0, 1.0), 2.2)
                v_parts.append(gv_body)
                f_parts.append(gf + v_off)
                c_parts.append(np.tile(lin_c, (len(gv_body), 1)))
                v_off += len(gv_body)

        if v_parts:
            reg.add_link_mesh(
                np.concatenate(v_parts, axis=0),
                np.concatenate(f_parts, axis=0),
                vertex_colors_rgb=np.concatenate(c_parts, axis=0),
                name=bname,
            )
        else:
            reg.add_box_link((0.001, 0.001, 0.001), name=bname)
        kept_body_ids.append(bid)

    return reg, kept_body_ids


class MuJoCoSplitSpaceBridge:
    """Renders batched `(N, H, W, 4)` RGB-D directly from MuJoCo `mjData` lists or MJX GPU arrays."""

    def __init__(
        self,
        sensor: SplitSpaceSensor,
        body_ids: list[int],
        mount_body_id: int | None = None,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.sensor = sensor
        self.body_ids = body_ids
        self.mount_body_id = mount_body_id
        self.backend = getattr(sensor, "backend", "cuda")
        self.dev = sensor.dev
        self._body_idx_t = torch.tensor(body_ids, dtype=torch.long, device=self.dev)

    def render_mjdata_batch(
        self,
        mj_data_or_list: Any,
        cam_pos_w: np.ndarray | torch.Tensor | None = None,
        cam_quat_wxyz: np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Accepts a single `mjData`, a sequence of `N` `mjData` instances, or batched `(xpos, xquat)` tensors."""
        if isinstance(mj_data_or_list, (list, tuple)):
            xpos_np = np.stack([d.xpos for d in mj_data_or_list], axis=0).astype(np.float32)
            xquat_np = np.stack([d.xquat for d in mj_data_or_list], axis=0).astype(np.float32)
            xpos = torch.from_numpy(xpos_np).to(self.dev)
            xquat = torch.from_numpy(xquat_np).to(self.dev)
        elif hasattr(mj_data_or_list, "xpos") and hasattr(mj_data_or_list, "xquat"):
            xp = mj_data_or_list.xpos
            xq = mj_data_or_list.xquat
            xpos = torch.as_tensor(np.asarray(xp), dtype=torch.float32, device=self.dev)
            xquat = torch.as_tensor(np.asarray(xq), dtype=torch.float32, device=self.dev)
            if xpos.ndim == 2:
                xpos = xpos.unsqueeze(0)
                xquat = xquat.unsqueeze(0)
        else:
            raise TypeError("Expected mujoco.MjData, list[mujoco.MjData], or MJX Data with .xpos/.xquat.")

        n = xpos.shape[0]
        dyn_states = torch.cat([xpos[:, self._body_idx_t, :], xquat[:, self._body_idx_t, :]], dim=-1)

        if cam_pos_w is not None and cam_quat_wxyz is not None:
            b_pos = torch.as_tensor(cam_pos_w, dtype=torch.float32, device=self.dev).expand(n, 3)
            b_quat = torch.as_tensor(cam_quat_wxyz, dtype=torch.float32, device=self.dev).expand(n, 4)
        elif self.mount_body_id is not None:
            b_pos = xpos[:, self.mount_body_id, :]
            b_quat = xquat[:, self.mount_body_id, :]
        else:
            b_pos = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
            b_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev).expand(n, 4)

        return self.sensor.render_from_isaac_states(
            base_pos_w=b_pos,
            base_quat_wxyz=b_quat,
            dynamic_link_states_w=dyn_states,
        )

    render = render_mjdata_batch

    def close(self) -> None:
        close_fn = getattr(self.sensor, "close", None)
        if close_fn is not None:
            close_fn()


def attach_uniraster_to_mujoco(
    mj_model: Any,
    capsule_path: str | Path,
    num_envs: int = 1,
    width: int = 128,
    height: int = 128,
    fov_deg: float = 78.0,
    mount_body_name: str | None = None,
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    device: str | torch.device = "auto",
) -> MuJoCoSplitSpaceBridge:
    """Attaches SplitSpace to MuJoCo; on macOS `auto` selects Metal with CPU physics.

    Args are unchanged apart from `device`: use `auto` (Metal on macOS, CUDA elsewhere),
    `metal`, or an explicit CUDA device. Metal accepts CPU `mjData` and batches thereof;
    MJX GPU arrays remain a CUDA-only path.
    """
    import mujoco

    requested_device = str(device).lower()
    if requested_device == "auto":
        requested_device = "metal" if platform.system() == "Darwin" else "cuda:0"
    is_metal = requested_device.startswith("metal")
    if is_metal and platform.system() != "Darwin":
        raise RuntimeError("device='metal' requires macOS; use device='cuda:0' for MuJoCo on Linux/Windows.")

    reg, body_ids = extract_mujoco_dynamic_meshes(mj_model)
    mount_id = None
    if mount_body_name is not None:
        mid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, mount_body_name)
        if mid < 0:
            raise ValueError(f"MuJoCo mount body {mount_body_name!r} does not exist.")
        mount_id = int(mid)

    cfg = SplitSpaceCameraCfg(
        capsule_path=capsule_path,
        width=width,
        height=height,
        fov_deg=fov_deg,
        offset_pos=offset_pos,
        offset_quat_wxyz=offset_quat_wxyz,
    )
    sensor = SplitSpaceSensor(cfg=cfg, num_envs=num_envs, device=requested_device, dynamic_meshes=reg)
    return MuJoCoSplitSpaceBridge(
        sensor=sensor, body_ids=body_ids, mount_body_id=mount_id, device=requested_device
    )
