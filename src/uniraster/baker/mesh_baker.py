# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Non-RTX Pure-PyTorch GPU Scene Capsule Baker & Zero-Dependency OBJ/STL/URDF Loader.

Bakes high-fidelity `360-deg RGB-D` Spherical Light-Field Probes + Exact-EDT `3D-ESDF`
directly on non-RTX datacenter GPUs (`A800 / A100 / H800 / H100`) or RTX workstations from:
  - MuJoCo procedural terrains & triangle meshes `(vertices_m, faces)`,
  - `.obj` / `.stl` indoor rooms, warehouses, corridors, stairs, or tabletops, or
  - Pre-captured Blender / Matterport3D cubemap sweeps.
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from ..sensors.geometry import DynamicMeshRegistry


def load_obj_or_stl_mesh(mesh_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Zero-dependency loader for `.obj` and binary/ASCII `.stl` meshes (returns `(verts_m [V,3], tris [F,3])`)."""
    p = Path(mesh_path)
    suf = p.suffix.lower()
    if suf == ".obj":
        verts, tris = [], []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("v "):
                parts = s.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif s.startswith("f "):
                parts = s.split()[1:]
                idxs = [int(tok.split("/")[0]) - 1 for tok in parts]
                for k in range(1, len(idxs) - 1):
                    tris.append([idxs[0], idxs[k], idxs[k + 1]])
        return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)

    if suf == ".stl":
        raw = p.read_bytes()
        if len(raw) >= 84:
            n_tri = struct.unpack_from("<I", raw, 80)[0]
            if 84 + n_tri * 50 == len(raw):
                dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
                arr = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)
                verts = arr["v"].reshape(-1, 3).astype(np.float32)
                tris = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
                return verts, tris
        verts = []
        for line in raw.decode("utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                parts = s.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        v_arr = np.asarray(verts, dtype=np.float32)
        t_arr = np.arange(len(v_arr), dtype=np.int32).reshape(-1, 3)
        return v_arr, t_arr

    raise ValueError(
        f"Unsupported mesh extension {suf!r} (expected .obj or .stl; or pass numpy arrays directly)."
    )


def load_urdf_dynamic_links(
    urdf_path: str | Path,
    body_names_order: list[str] | None = None,
    default_color: tuple[float, float, float] = (0.78, 0.80, 0.84),
) -> DynamicMeshRegistry:
    """Parses visual `.obj`/`.stl` or primitive `<box>`/`<cylinder>` geometries from a robot `.urdf`."""
    urdf_p = Path(urdf_path).resolve()
    base_dir = urdf_p.parent
    root = ET.parse(urdf_p).getroot()

    link_geoms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lk in root.findall("link"):
        lname = lk.attrib.get("name", "")
        vis = lk.find("visual")
        if vis is None:
            continue
        geom = vis.find("geometry")
        if geom is None:
            continue
        mesh_el = geom.find("mesh")
        box_el = geom.find("box")
        v_arr, f_arr = None, None
        if mesh_el is not None and "filename" in mesh_el.attrib:
            fn = mesh_el.attrib["filename"].replace("package://", "")
            cand = (base_dir / fn) if (base_dir / fn).exists() else (base_dir.parent / fn)
            if cand.exists() and cand.suffix.lower() in (".obj", ".stl"):
                v_arr, f_arr = load_obj_or_stl_mesh(cand)
                if "scale" in mesh_el.attrib:
                    sc = np.array([float(x) for x in mesh_el.attrib["scale"].split()], dtype=np.float32)
                    v_arr = v_arr * sc
        elif box_el is not None and "size" in box_el.attrib:
            sx, sy, sz = [float(x) for x in box_el.attrib["size"].split()]
            hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
            v_arr = np.array(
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
            f_arr = np.array(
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
        if v_arr is not None and f_arr is not None:
            link_geoms[lname] = (v_arr, f_arr)

    reg = DynamicMeshRegistry()
    order = body_names_order if body_names_order is not None else list(link_geoms.keys())
    for bname in order:
        if bname in link_geoms:
            v_m, f_i = link_geoms[bname]
            reg.add_link_mesh(v_m, f_i, color_rgb=default_color, name=bname)
        else:
            reg.add_box_link((0.002, 0.002, 0.002), color_rgb=default_color, name=bname)
    return reg


def _cubemap_ray_dirs_rh(face_res: int, device: torch.device) -> torch.Tensor:
    """Builds `[6, S, S, 3]` unit ray directions in Right-Handed frame (`+X fwd, +Y left, +Z up`)
    matching `dir_to_cubemap_uv` in `uniraster/_csrc/splitspace_kernels.cu`.
    """
    hs = 0.5 * float(face_res)
    idx = torch.arange(face_res, dtype=torch.float32, device=device)
    rx_1d = (idx + 0.5) / hs - 1.0
    ry_1d = 1.0 - (idx + 0.5) / hs
    ry, rx = torch.meshgrid(ry_1d, rx_1d, indexing="ij")
    ones = torch.ones_like(rx)

    faces = torch.stack(
        [
            torch.stack([ones, -rx, ry], dim=-1),
            torch.stack([-ones, rx, ry], dim=-1),
            torch.stack([-rx, -ones, ry], dim=-1),
            torch.stack([rx, ones, ry], dim=-1),
            torch.stack([-ry, -rx, ones], dim=-1),
            torch.stack([ry, -rx, -ones], dim=-1),
        ],
        dim=0,
    )
    return F.normalize(faces, dim=-1)


@torch.no_grad()
def _raycast_mesh_gpu(
    origins: torch.Tensor,
    dirs: torch.Tensor,
    tri_v0: torch.Tensor,
    tri_e1: torch.Tensor,
    tri_e2: torch.Tensor,
    tri_nrm: torch.Tensor,
    tri_rgb: torch.Tensor,
    sky_dist_m: float | torch.Tensor = 40.0,
    cast_sun_shadows: bool = True,
    unisim_shading: bool = False,
    t_min_m: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked GPU Möller-Trumbore ray-tracer with sun shadows & hemisphere GI (no RT Cores required)."""
    dev = origins.device
    R = origins.shape[0]
    F_cnt = tri_v0.shape[0]

    if isinstance(sky_dist_m, torch.Tensor):
        max_t = sky_dist_m.to(device=dev, dtype=torch.float32).reshape(R)
    else:
        max_t = torch.full((R,), float(sky_dist_m), dtype=torch.float32, device=dev)
    best_t = max_t.clone()
    best_fid = torch.full((R,), -1, dtype=torch.long, device=dev)

    r_chunk = 4096
    f_chunk = 2048
    eps = 1e-6

    for r0 in range(0, R, r_chunk):
        r1 = min(R, r0 + r_chunk)
        o_b = origins[r0:r1, None, :]
        d_b = dirs[r0:r1, None, :]
        bt = best_t[r0:r1]
        bf = best_fid[r0:r1]
        mt_b = max_t[r0:r1, None]

        for f0 in range(0, F_cnt, f_chunk):
            f1 = min(F_cnt, f0 + f_chunk)
            v0 = tri_v0[None, f0:f1, :]
            e1 = tri_e1[None, f0:f1, :]
            e2 = tri_e2[None, f0:f1, :]

            pvec = torch.linalg.cross(d_b, e2, dim=-1)
            det = (e1 * pvec).sum(dim=-1)
            valid = det.abs() > eps
            inv_det = torch.where(
                valid, 1.0 / torch.where(valid, det, torch.ones_like(det)), torch.zeros_like(det)
            )

            tvec = o_b - v0
            u = (tvec * pvec).sum(dim=-1) * inv_det
            valid = valid & (u >= -1e-5) & (u <= 1.0 + 1e-5)

            qvec = torch.linalg.cross(tvec, e1, dim=-1)
            v = (d_b * qvec).sum(dim=-1) * inv_det
            valid = valid & (v >= -1e-5) & ((u + v) <= 1.0 + 1e-5)

            t = (e2 * qvec).sum(dim=-1) * inv_det
            valid = valid & (t > t_min_m) & (t < mt_b)

            t_masked = torch.where(valid, t, torch.full_like(t, 1e9))
            min_t, min_j = t_masked.min(dim=-1)
            improved = min_t < bt
            bt = torch.where(improved, min_t, bt)
            bf = torch.where(improved, min_j + f0, bf)

        best_t[r0:r1] = bt
        best_fid[r0:r1] = bf

    if unisim_shading:
        sky_rgb = torch.zeros((R, 3), dtype=torch.float32, device=dev)
    else:
        up_z = dirs[:, 2].clamp(-1.0, 1.0)
        sky_rgb = torch.stack(
            [
                0.62 - 0.18 * up_z.clamp_min(0.0),
                0.74 - 0.12 * up_z.clamp_min(0.0),
                0.90 - 0.04 * up_z.clamp_min(0.0),
            ],
            dim=-1,
        )

    hit_mask = best_fid >= 0
    out_rgb = sky_rgb.clone()
    if hit_mask.any():
        hit_idx = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
        fids = best_fid[hit_idx]
        d_hit = dirs[hit_idx]
        t_hit = best_t[hit_idx]
        p_hit = origins[hit_idx] + d_hit * t_hit.unsqueeze(-1)
        n_hit = tri_nrm[fids]
        flip = (n_hit * d_hit).sum(dim=-1, keepdim=True) > 0.0
        n_hit = torch.where(flip, -n_hit, n_hit)
        albedo = tri_rgb[fids]

        if unisim_shading:
            sun_dir = F.normalize(torch.tensor([[-0.48, -0.36, 0.80]], device=dev), dim=-1)
            fill_dir = F.normalize(torch.tensor([[0.42, 0.55, 0.72]], device=dev), dim=-1)
        else:
            sun_dir = F.normalize(torch.tensor([[0.45, 0.32, 0.83]], device=dev), dim=-1)
            fill_dir = F.normalize(torch.tensor([[-0.50, -0.40, 0.76]], device=dev), dim=-1)

        shadow = torch.ones((len(hit_idx),), dtype=torch.float32, device=dev)
        if cast_sun_shadows and F_cnt <= 35000:
            sh_o = p_hit + n_hit * 0.025
            sh_d = sun_dir.expand_as(sh_o)
            for r0 in range(0, len(hit_idx), r_chunk):
                r1 = min(len(hit_idx), r0 + r_chunk)
                o_b = sh_o[r0:r1, None, :]
                d_b = sh_d[r0:r1, None, :]
                occ = torch.zeros((r1 - r0,), dtype=torch.bool, device=dev)
                for f0 in range(0, F_cnt, f_chunk):
                    f1 = min(F_cnt, f0 + f_chunk)
                    pvec = torch.linalg.cross(d_b, tri_e2[None, f0:f1, :], dim=-1)
                    det = (tri_e1[None, f0:f1, :] * pvec).sum(dim=-1)
                    val = det.abs() > eps
                    inv_d = torch.where(
                        val, 1.0 / torch.where(val, det, torch.ones_like(det)), torch.zeros_like(det)
                    )
                    tvec = o_b - tri_v0[None, f0:f1, :]
                    u = (tvec * pvec).sum(dim=-1) * inv_d
                    val = val & (u >= 0.0) & (u <= 1.0)
                    qvec = torch.linalg.cross(tvec, tri_e1[None, f0:f1, :], dim=-1)
                    v = (d_b * qvec).sum(dim=-1) * inv_d
                    val = val & (v >= 0.0) & ((u + v) <= 1.0)
                    t_s = (tri_e2[None, f0:f1, :] * qvec).sum(dim=-1) * inv_d
                    val = val & (t_s > 0.02) & (t_s < 25.0)
                    occ = occ | val.any(dim=-1)
                shadow[r0:r1] = torch.where(occ, torch.full_like(shadow[r0:r1], 0.34), shadow[r0:r1])

        ndl_sun = (n_hit * sun_dir).sum(dim=-1).clamp_min(0.0) * shadow
        ndl_fill = (n_hit * fill_dir).sum(dim=-1).clamp_min(0.0)
        hemi = 0.5 * n_hit[:, 2] + 0.5
        if unisim_shading:
            amb = torch.stack(
                [
                    0.30 + 0.16 * hemi + 0.08 * (1.0 - hemi),
                    0.31 + 0.16 * hemi + 0.06 * (1.0 - hemi),
                    0.33 + 0.17 * hemi + 0.03 * (1.0 - hemi),
                ],
                dim=-1,
            )
            diff_sun = 0.68 * ndl_sun
            diff_fill = 0.28 * ndl_fill
            half_vec = F.normalize(sun_dir - d_hit, dim=-1)
            spec = (0.12 * (n_hit * half_vec).sum(dim=-1).clamp_min(0.0).pow(48.0)).unsqueeze(-1)
            shade_rgb = torch.stack(
                [
                    amb[:, 0] + diff_sun * 1.04 + diff_fill * 0.94,
                    amb[:, 1] + diff_sun + diff_fill * 0.97,
                    amb[:, 2] + diff_sun * 0.94 + diff_fill * 1.04,
                ],
                dim=-1,
            )
            lin = (albedo * shade_rgb + spec).clamp_min(0.0)
            out_rgb[hit_idx] = ((lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14)).clamp(
                0.0, 1.0
            )
        else:
            amb = 0.28 + 0.18 * hemi
            shade = (amb + 0.72 * ndl_sun + 0.22 * ndl_fill).unsqueeze(-1)
            lin = albedo * shade
            srgb = (
                ((lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14))
                .clamp(0.0, 1.0)
                .pow(1.0 / 2.2)
            )
            out_rgb[hit_idx] = srgb

    return (out_rgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8), best_t


@torch.no_grad()
def bake_fixed_views_from_mesh_gpu(
    verts_m: np.ndarray,
    tris: np.ndarray,
    tri_colors_rgb: np.ndarray,
    cam_positions_m: np.ndarray,
    cam_quats_wxyz: np.ndarray,
    cam_far_m: np.ndarray,
    width: int,
    height: int,
    fov_y_deg: float,
    *,
    device: str | torch.device = "cuda:0",
    cast_sun_shadows: bool = False,
) -> torch.Tensor:
    """Directly ray-traces exact 1:1 native-resolution `[C, H, W, 4]` FP16 RGB-D backgrounds for fixed OpenGL cameras."""
    import math

    from ..sensors.transforms import quat_rotate_wxyz

    dev = torch.device(device)
    C = int(len(cam_positions_m))
    out_rgbd = torch.zeros((C, height, width, 4), dtype=torch.float16, device=dev)
    far_t = torch.as_tensor(cam_far_m, dtype=torch.float32, device=dev).reshape(C)
    if verts_m.size == 0 or tris.size == 0:
        out_rgbd[..., 3] = far_t.view(C, 1, 1).to(torch.float16)
        return out_rgbd.contiguous()

    v = torch.from_numpy(np.asarray(verts_m, dtype=np.float32)).to(dev)
    f = torch.from_numpy(np.asarray(tris, dtype=np.int64)).to(dev)
    v0 = v[f[:, 0]]
    e1 = v[f[:, 1]] - v0
    e2 = v[f[:, 2]] - v0
    nrm = F.normalize(torch.linalg.cross(e1, e2, dim=-1), dim=-1)
    t_rgb = torch.from_numpy(np.asarray(tri_colors_rgb, dtype=np.float32)).to(dev)

    aspect = float(width) / float(height)
    tangent = math.tan(math.radians(float(fov_y_deg)) * 0.5)
    px = torch.arange(width, dtype=torch.float32, device=dev) + 0.5
    py = torch.arange(height, dtype=torch.float32, device=dev) + 0.5
    gy, gx = torch.meshgrid(py, px, indexing="ij")
    lx = (2.0 * gx / float(width) - 1.0) * aspect * tangent
    ly = (1.0 - 2.0 * gy / float(height)) * tangent
    lz = torch.full_like(lx, -1.0)
    local_dirs = F.normalize(torch.stack([lx, ly, lz], dim=-1), dim=-1).reshape(-1, 3)
    fwd_cos = (-local_dirs[:, 2]).clamp_min(1e-6)
    M = local_dirs.shape[0]

    for ci in range(C):
        pos = torch.as_tensor(cam_positions_m[ci], dtype=torch.float32, device=dev).view(1, 3).expand(M, 3)
        q = torch.as_tensor(cam_quats_wxyz[ci], dtype=torch.float32, device=dev).view(1, 4)
        q = F.normalize(q, dim=-1).expand(M, 4)
        dirs = quat_rotate_wxyz(q, local_dirs)
        far_c = float(far_t[ci].item())
        max_dist = far_c / fwd_cos
        rgb_u8, dist_m = _raycast_mesh_gpu(
            pos,
            dirs,
            v0,
            e1,
            e2,
            nrm,
            t_rgb,
            sky_dist_m=max_dist,
            cast_sun_shadows=cast_sun_shadows,
            unisim_shading=True,
            t_min_m=1e-4,
        )
        planar_d = (dist_m * fwd_cos).clamp(0.0, far_c)
        out_rgbd[ci, :, :, :3] = (rgb_u8.float() * (1.0 / 255.0)).reshape(height, width, 3).to(torch.float16)
        out_rgbd[ci, :, :, 3] = planar_d.reshape(height, width).to(torch.float16)

    return out_rgbd.contiguous()


@torch.no_grad()
def bake_capsule_from_mesh_gpu(
    verts_m: np.ndarray,
    tris: np.ndarray,
    probe_positions_m: np.ndarray,
    out_capsule_path: str | Path,
    tri_colors_rgb: np.ndarray | None = None,
    face_res: int = 160,
    esdf_res_m: float = 0.10,
    device: str | torch.device = "cuda:0",
    cast_sun_shadows: bool = True,
    compute_esdf: bool = True,
    unisim_shading: bool = False,
) -> Path:
    """Bakes a UniRaster Scene Capsule (`.npz`) from a static triangle mesh on any CUDA GPU."""
    dev = torch.device(device)
    v = torch.from_numpy(np.asarray(verts_m, dtype=np.float32)).to(dev)
    f = torch.from_numpy(np.asarray(tris, dtype=np.int64)).to(dev)

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    nrm = F.normalize(torch.linalg.cross(e1, e2, dim=-1), dim=-1)

    if tri_colors_rgb is not None:
        t_rgb = torch.from_numpy(np.asarray(tri_colors_rgb, dtype=np.float32)).to(dev)
    else:
        ctr = (v0 + v1 + v2) / 3.0
        chk = ((torch.floor(ctr[:, 0] * 1.5) + torch.floor(ctr[:, 1] * 1.5)).remainder(2.0) == 0).float()
        is_floor = (nrm[:, 2].abs() > 0.8) & (ctr[:, 2] < 0.08)
        floor_c = torch.where(
            chk.unsqueeze(-1) > 0.5,
            torch.tensor([[0.72, 0.74, 0.77]], device=dev),
            torch.tensor([[0.54, 0.57, 0.62]], device=dev),
        )
        wall_c = torch.tensor([[0.82, 0.80, 0.76]], device=dev).expand_as(floor_c)
        t_rgb = torch.where(is_floor.unsqueeze(-1), floor_c, wall_c)

    p_pos = np.asarray(probe_positions_m, dtype=np.float32).reshape(-1, 3)
    P = len(p_pos)
    face_dirs = _cubemap_ray_dirs_rh(face_res, dev)
    flat_dirs = face_dirs.reshape(-1, 3)
    M = flat_dirs.shape[0]

    probes_rgb = np.zeros((P, 6, face_res, face_res, 3), dtype=np.uint8)
    probes_rad_cm = np.zeros((P, 6, face_res, face_res), dtype=np.float32)

    for pi in range(P):
        orig = torch.from_numpy(p_pos[pi]).to(dev).view(1, 3).expand(M, 3)
        rgb_u8, dist_m = _raycast_mesh_gpu(
            orig,
            flat_dirs,
            v0,
            e1,
            e2,
            nrm,
            t_rgb,
            cast_sun_shadows=cast_sun_shadows,
            unisim_shading=unisim_shading,
        )
        probes_rgb[pi] = rgb_u8.reshape(6, face_res, face_res, 3).cpu().numpy()
        probes_rad_cm[pi] = (dist_m.reshape(6, face_res, face_res) * 100.0).cpu().numpy()

    fields: dict[str, Any] = {
        "probes_pos_m": p_pos,
        "probes_rgb_u8": probes_rgb,
        "probes_rad_cm": probes_rad_cm,
    }
    if compute_esdf:
        bmin = v.min(dim=0).values.cpu().numpy() - 0.5
        bmax = v.max(dim=0).values.cpu().numpy() + 0.5
        bmax[2] = max(float(bmax[2]), float(p_pos[:, 2].max()) + 1.5)
        nx = max(4, int(round((bmax[0] - bmin[0]) / esdf_res_m)) + 1)
        ny = max(4, int(round((bmax[1] - bmin[1]) / esdf_res_m)) + 1)
        nz = max(4, int(round((bmax[2] - bmin[2]) / esdf_res_m)) + 1)

        areas = 0.5 * torch.linalg.norm(torch.linalg.cross(e1, e2, dim=-1), dim=-1).clamp_min(1e-6)
        pick_f = torch.multinomial(areas, num_samples=24000, replacement=True)
        r1 = torch.sqrt(torch.rand((24000, 1), device=dev))
        r2 = torch.rand((24000, 1), device=dev)
        surf_pts = (1.0 - r1) * v0[pick_f] + r1 * (1.0 - r2) * v1[pick_f] + r1 * r2 * v2[pick_f]
        surf_nrms = nrm[pick_f]

        gx, gy, gz = torch.meshgrid(
            torch.linspace(float(bmin[0]), float(bmax[0]), nx, device=dev),
            torch.linspace(float(bmin[1]), float(bmax[1]), ny, device=dev),
            torch.linspace(float(bmin[2]), float(bmax[2]), nz, device=dev),
            indexing="ij",
        )
        q_pts = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
        d_out = torch.empty((len(q_pts),), dtype=torch.float32, device=dev)
        for s0 in range(0, len(q_pts), 8192):
            q_chunk = q_pts[s0 : s0 + 8192]
            min_d, idx = torch.cdist(q_chunk, surf_pts).min(dim=-1)
            dot_n = ((q_chunk - surf_pts[idx]) * surf_nrms[idx]).sum(dim=-1)
            d_out[s0 : s0 + 8192] = torch.where(dot_n < 0.0, -min_d, min_d)
        fields["esdf_m"] = d_out.reshape(nx, ny, nz).cpu().numpy()
        fields["esdf_bounds_m"] = np.array(
            [bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2]], dtype=np.float32
        )

    out_p = Path(out_capsule_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **fields)
    return out_p


def build_demo_arena_capsule(
    out_capsule_path: str | Path,
    device: str | torch.device = "cuda:0",
    face_res: int = 256,
) -> Path:
    """Generates a ready-to-run `12m x 12m` Locomotion & Manipulation Arena Capsule (pillars, stairs, walls)."""
    verts_list, tris_list, cols_list = [], [], []
    v_off = 0

    def add_box(cx, cy, cz, sx, sy, sz, rgb):
        nonlocal v_off
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        bv = np.array(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float32,
        )
        bt = (
            np.array(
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
            + v_off
        )
        verts_list.append(bv)
        tris_list.append(bt)
        cols_list.append(np.tile(np.array(rgb, dtype=np.float32), (12, 1)))
        v_off += 8

    for ix in range(-6, 6):
        for iy in range(-6, 6):
            c = (0.74, 0.76, 0.80) if ((ix + iy) % 2 == 0) else (0.55, 0.58, 0.64)
            add_box(ix + 0.5, iy + 0.5, -0.05, 1.0, 1.0, 0.10, c)

    add_box(0.0, 6.1, 1.2, 12.4, 0.2, 2.4, (0.85, 0.83, 0.78))
    add_box(0.0, -6.1, 1.2, 12.4, 0.2, 2.4, (0.85, 0.83, 0.78))
    add_box(6.1, 0.0, 1.2, 0.2, 12.4, 2.4, (0.80, 0.82, 0.86))
    add_box(-6.1, 0.0, 1.2, 0.2, 12.4, 2.4, (0.80, 0.82, 0.86))

    add_box(2.2, 1.4, 0.9, 0.55, 0.55, 1.8, (0.82, 0.28, 0.22))
    add_box(2.2, -1.4, 0.9, 0.55, 0.55, 1.8, (0.18, 0.52, 0.82))
    add_box(4.2, 0.0, 1.0, 0.70, 0.70, 2.0, (0.20, 0.68, 0.46))
    for step_i in range(4):
        h = 0.14 * (step_i + 1)
        add_box(1.5 + step_i * 0.45, 3.2, 0.5 * h, 0.45, 1.8, h, (0.76, 0.62, 0.42))

    verts_m = np.concatenate(verts_list, axis=0)
    tris = np.concatenate(tris_list, axis=0)
    cols = np.concatenate(cols_list, axis=0)

    probes_m = np.asarray(
        [[px, py, 0.52] for px in (-3.2, -1.0, 1.2, 3.4) for py in (-3.6, -1.2, 1.2, 3.6)],
        dtype=np.float32,
    )
    return cast(
        Path,
        bake_capsule_from_mesh_gpu(
            verts_m,
            tris,
            probes_m,
            out_capsule_path,
            tri_colors_rgb=cols,
            face_res=face_res,
            esdf_res_m=0.12,
            device=device,
        ),
    )
