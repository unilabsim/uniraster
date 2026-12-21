# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""CUDA spherical light-field sensor with dynamic articulated mesh fusion."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..ops.compiler import ensure_uniraster_cuda_lib
from ..ops.esdf import ESDFCollider
from .config import CameraDataCompat, SplitSpaceCameraCfg
from .constants import CUDA_MAX_GRID_Y, MAX_TILE_TRIS, TILE_SZ
from .geometry import DynamicMeshRegistry
from .transforms import quat_mul_wxyz, quat_rotate_wxyz
from .visual_dr import VisualDRController

# An optical axis within this cosine of vertical is treated as exactly vertical.
# Below it the generic yaw and roll are read from vectors shorter than 1e-4 and
# drift with float32 noise; above it the vertical form would ignore a real tilt.
_VERTICAL_AXIS_TOLERANCE = 1e-4


class _CudaRgbTexture:
    def __init__(self, lib: ctypes.CDLL, handle: int, rgba: torch.Tensor, dev: torch.device) -> None:
        self.lib = lib
        self.handle = handle
        self.rgba = rgba
        self.dev = dev

    def close(self) -> None:
        if self.handle:
            try:
                with torch.cuda.device(self.dev):
                    self.lib.uniraster_cuda_destroy_rgb_texture(self.handle)
            finally:
                self.handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _CudaProbeCubemaps:
    def __init__(self, lib: ctypes.CDLL, handle: int, dev: torch.device) -> None:
        self.lib = lib
        self.handle = handle
        self.dev = dev

    def close(self) -> None:
        if self.handle:
            try:
                with torch.cuda.device(self.dev):
                    self.lib.uniraster_cuda_destroy_probe_cubemaps(self.handle)
            finally:
                self.handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class SplitSpaceSensor:
    """High-throughput CUDA SplitSpace RGB-D sensor with multi-agent occlusion."""

    def __new__(
        cls,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, Any] | None = None,
    ) -> SplitSpaceSensor:
        if cls is SplitSpaceSensor and str(device).lower().startswith("metal"):
            from .metal import MetalSplitSpaceSensor

            return object.__new__(MetalSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.cams_per_world = max(1, int(cfg.cams_per_world))
        self.num_worlds = max(1, (self.num_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.dev = torch.device(device)

        lib_path = ensure_uniraster_cuda_lib(self.dev)
        self.lib = ctypes.CDLL(str(lib_path))
        self._fn = self.lib.uniraster_cuda_render_lightfield_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 7
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int
        self._fn_dr = self.lib.uniraster_cuda_render_lightfield_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 20
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int
        self._fn_sensor_dr = self.lib.uniraster_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 7 + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int
        # HIP samples RGB and depth directly from the shared probe tensors.
        use_cuda_textures = not torch.version.hip
        if use_cuda_textures:
            self.lib.uniraster_cuda_create_rgb_texture.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self.lib.uniraster_cuda_create_rgb_texture.restype = ctypes.c_int
            self.lib.uniraster_cuda_destroy_rgb_texture.argtypes = [ctypes.c_uint64]
            self.lib.uniraster_cuda_destroy_rgb_texture.restype = ctypes.c_int

            self.lib.uniraster_cuda_create_probe_cubemaps.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.lib.uniraster_cuda_create_probe_cubemaps.restype = ctypes.c_int
            self.lib.uniraster_cuda_destroy_probe_cubemaps.argtypes = [ctypes.c_void_p]
            self.lib.uniraster_cuda_destroy_probe_cubemaps.restype = ctypes.c_int

        self._fn_v4 = self.lib.uniraster_cuda_render_lightfield_v4_batch
        self._fn_v4.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 12
            + [ctypes.c_int] * 11
            + [
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
        )
        self._fn_v4.restype = ctypes.c_int

        self._fn_fused = self.lib.uniraster_cuda_render_batch_fused
        self._fn_fused.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 16
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_fused.restype = ctypes.c_int

        self._has_user_dyn = dynamic_meshes is not None and dynamic_meshes.num_links > 0
        reg = dynamic_meshes if dynamic_meshes is not None else DynamicMeshRegistry()
        md = reg.build_dict()
        self.link_names = list(reg.link_names)

        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.W = int(cfg.width)
        self.H = int(cfg.height)

        with torch.cuda.device(self.dev):
            if shared_scene_tensors is not None:
                self.probes_pos = shared_scene_tensors["probes_pos"]
                self.probes_rgb = shared_scene_tensors["probes_rgb"]
                self.probes_rad = shared_scene_tensors["probes_rad"]
                self.esdf_collider: ESDFCollider | None = shared_scene_tensors.get("esdf_collider")  # type: ignore[assignment]
                self.has_esdf = self.esdf_collider is not None
                self.v_pos = shared_scene_tensors.get("v_pos")
                self.v_nrm = shared_scene_tensors.get("v_nrm")
                self.v_col = shared_scene_tensors.get("v_col")
                self.v_link = shared_scene_tensors.get("v_link")
                self.tris = shared_scene_tensors.get("tris")
            else:
                cap = np.load(Path(cfg.capsule_path), allow_pickle=False)
                if "probes_pos_cm" in cap.files:
                    p_pos_cm = cap["probes_pos_cm"].astype(np.float32)
                else:
                    pm = cap["probes_pos_m"].astype(np.float32)
                    p_pos_cm = np.stack([pm[:, 0] * 100.0, -pm[:, 1] * 100.0, pm[:, 2] * 100.0], axis=-1)
                p_rgb = cap["probes_rgb_u8"].astype(np.uint8)
                p_rad_cm = (
                    cap["probes_rad_cm"].astype(np.float32)
                    if "probes_rad_cm" in cap.files
                    else cap["probes_rad_m"].astype(np.float32) * 100.0
                )
                self.probes_pos = torch.from_numpy(p_pos_cm).to(self.dev).contiguous()
                self.probes_rgb = torch.from_numpy(p_rgb).to(self.dev).contiguous()
                self.probes_rad = torch.from_numpy(p_rad_cm).to(self.dev).contiguous()
                self.has_esdf = "esdf_m" in cap.files and "esdf_bounds_m" in cap.files
                if self.has_esdf:
                    self.esdf_collider = ESDFCollider(cap["esdf_m"], cap["esdf_bounds_m"], device=self.dev)
                else:
                    self.esdf_collider = None
                self.v_pos = None

            if self.v_pos is None:
                self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
                self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
                self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
                self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
                self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()

            self._has_tabletop = bool(
                self._has_user_dyn and self.v_col is not None and (self.v_col[:, 3] < -1.5).any().item()
            )

            self.P = int(self.probes_pos.shape[0])
            self.S = int(self.probes_rgb.shape[2])
            # Pad once for aligned uchar4 loads. Export the padded tensor so
            # additional cameras share its storage. Capsules stay RGB8 on disk.
            if torch.version.hip:
                if self.probes_rgb.shape[-1] == 3:
                    self.probes_rgb = F.pad(self.probes_rgb, (0, 1), value=255)
                elif self.probes_rgb.shape[-1] != 4:
                    raise ValueError("HIP probes must contain RGB or padded RGBA texels")
            if torch.version.hip and 6 * self.S * self.S > 2**32:
                raise ValueError("HIP requires at most 2^32 texels per six-face probe")

            cm_owner: _CudaProbeCubemaps | None = (
                shared_scene_tensors.get("cubemap_owner") if shared_scene_tensors is not None else None
            )
            if use_cuda_textures and cm_owner is None:
                cm_ptr = ctypes.c_void_p()
                cm_err = self.lib.uniraster_cuda_create_probe_cubemaps(
                    self.probes_rgb.data_ptr(),
                    self.probes_rad.data_ptr(),
                    self.P,
                    self.S,
                    ctypes.byref(cm_ptr),
                )
                if cm_err == 0 and cm_ptr.value:
                    cm_owner = _CudaProbeCubemaps(self.lib, int(cm_ptr.value), self.dev)
            self._cubemap_owner = cm_owner
            self._cubemap_handle = cm_owner.handle if cm_owner is not None else 0

            owner: _CudaRgbTexture | None = (
                shared_scene_tensors.get("rgb_texture_owner") if shared_scene_tensors is not None else None
            )
            if use_cuda_textures and owner is None and self._cubemap_handle == 0:
                rgba = torch.empty((*self.probes_rgb.shape[:-1], 4), dtype=torch.uint8, device=self.dev)
                rgba[..., :3] = self.probes_rgb
                rgba[..., 3] = 255
                handle = ctypes.c_uint64()
                error = self.lib.uniraster_cuda_create_rgb_texture(
                    rgba.data_ptr(), self.S, self.P * 6 * self.S, self.S * 4, ctypes.byref(handle)
                )
                if error == 0:
                    owner = _CudaRgbTexture(self.lib, handle.value, rgba, self.dev)
            self._rgb_texture_owner = owner
            self._rgb_texture = owner.handle if owner is not None else 0

            self._offset_pos = torch.tensor(cfg.offset_pos, dtype=torch.float32, device=self.dev).view(1, 3)
            oq = torch.tensor(cfg.offset_quat_wxyz, dtype=torch.float32, device=self.dev)
            self._offset_quat = (oq / torch.linalg.norm(oq).clamp_min(1e-8)).view(1, 4)

            self._basis_fwd = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.dev)
            self._basis_rgt = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
            self._basis_up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=self.dev)

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            if self._has_user_dyn:
                # Lossless per-tile cap: a tile can never hold more than T unique triangles.
                # Using 16-bit indices when T <= 65,535 shrinks tile_lists scratch VRAM by 8x-57x.
                self._tile_idx_u16 = self.T <= 65535
                self._max_tile_tris = min(MAX_TILE_TRIS, max(32, ((self.T + 31) // 32) * 32))
                tile_elem_bytes = 2 if self._tile_idx_u16 else 4
                bytes_per_cam = max(
                    1,
                    num_tiles * self._max_tile_tris * tile_elem_bytes
                    + max(1, self.V) * 32
                    + num_tiles * 4
                    + 80,
                )
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(self.dev)
                    out_bytes = self.num_envs * self.H * self.W * 8
                    budget_bytes = max(256 * 1024 * 1024, int((free_bytes - out_bytes) * 0.45))
                    vram_cap = max(self.cams_per_world, budget_bytes // bytes_per_cam)
                except Exception:
                    vram_cap = int(cfg.max_scratch_cams)
                # L2-cache-aware chunk cap: keep pv_scratch + active tile_counts/lists resident in GPU L2
                # across project -> bin -> raster so intermediate vertex/tile traffic stays on-chip.
                try:
                    l2_bytes = int(getattr(torch.cuda.get_device_properties(self.dev), "L2_cache_size", 0))
                except Exception:
                    l2_bytes = 0
                if l2_bytes > 0:
                    l2_hot_per_cam = max(1, max(1, self.V) * 32 + num_tiles * 4 + 80)
                    l2_target_bytes = max(16 * 1024 * 1024, int(l2_bytes * 0.55))
                    l2_cap = max(512, self.cams_per_world, l2_target_bytes // l2_hot_per_cam)
                else:
                    l2_cap = int(cfg.max_scratch_cams)
                target_cams = min(max(int(cfg.max_scratch_cams), self.cams_per_world), vram_cap, l2_cap)
                aligned_chunk = max(
                    self.cams_per_world,
                    (target_cams // self.cams_per_world) * self.cams_per_world,
                )
                self._scratch_cams = min(self.num_envs, aligned_chunk)
            else:
                self._tile_idx_u16 = True
                self._max_tile_tris = 32
                # v4 uses 1D flattened grid launches (>65,535 cams in one shot with zero slicing)
                self._scratch_cams = self.num_envs

            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty(
                (self._scratch_cams, max(1, self.V), 8) if self._has_user_dyn else (1, 1, 8),
                dtype=torch.float32,
                device=self.dev,
            )
            self.tile_counts = torch.empty(
                (self._scratch_cams * num_tiles,), dtype=torch.int32, device=self.dev
            )
            tile_list_dtype = torch.int16 if self._tile_idx_u16 else torch.int32
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * self._max_tile_tris,) if self._has_user_dyn else (1,),
                dtype=tile_list_dtype,
                device=self.dev,
            )
            self.out_rgbd_f16 = torch.empty(
                (self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
            )
            self.out_obs_rgbd_f16: torch.Tensor | None = None
            self.out_rgb_u8: torch.Tensor | None = None

            self._dummy_lh_poses = torch.zeros(
                (self.num_worlds, self.num_links, 7), dtype=torch.float32, device=self.dev
            )
            self._dummy_lh_poses[:, :, 2] = -999999.0
            self._dummy_lh_poses[:, :, 6] = 1.0

            self.data = CameraDataCompat(
                output={},
                pos_w=torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev),
                quat_w=torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.dev),
            )

            self.visual_dr: VisualDRController | None = None
            eff_dr_cfg = cfg.visual_dr
            if eff_dr_cfg is not None and eff_dr_cfg.enabled:
                self.visual_dr = VisualDRController(
                    cfg=eff_dr_cfg,
                    num_cams=self.num_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=float(cfg.fov_deg),
                    max_depth_m=float(cfg.max_depth_m),
                    device=self.dev,
                )
                if eff_dr_cfg.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )
                self._sync_camera_data_intrinsics()

    def _sync_camera_data_intrinsics(self) -> None:
        if self.visual_dr is not None:
            self.data.focal_px = self.visual_dr.cam_intrinsics[:, 0]
            self.data.principal_point_px = self.visual_dr.cam_intrinsics[:, 1:3]
            self.data.fov_deg = self.visual_dr.fov_deg_eff
            self.data.intrinsic_matrices = self.visual_dr.build_intrinsic_matrices()

    def reset(self, env_ids: Any = None, seed: int | None = None, *, cam_ids: Any = None) -> None:
        """Resample episode-constant DR for selected world or camera indices."""
        if self.visual_dr is not None:
            self.visual_dr.reset(env_ids=env_ids, seed=seed, cam_ids=cam_ids)
            self._sync_camera_data_intrinsics()

    @property
    def device(self) -> str:
        return str(self.dev)

    def export_shared_tensors(self) -> dict[str, object]:
        """Share static scene and dynamic mesh buffers across multi-camera rigs."""
        return {
            "probes_pos": self.probes_pos,
            "probes_rgb": self.probes_rgb,
            "probes_rad": self.probes_rad,
            "rgb_texture_owner": self._rgb_texture_owner,
            "cubemap_owner": self._cubemap_owner,
            "esdf_collider": self.esdf_collider,
            "v_pos": self.v_pos,
            "v_nrm": self.v_nrm,
            "v_col": self.v_col,
            "v_link": self.v_link,
            "tris": self.tris,
        }

    def convert_rh_cam_to_cuda_deg(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``[N, 6]`` kernel cameras in centimetres and degrees.

        Each row is the camera position in the y-flipped kernel frame followed by
        pitch, yaw, and roll. The angles rebuild the OpenGL frame of
        ``base_quat_wxyz`` composed with the configured offset, including a
        vertical optical axis, so the image keeps that frame's up and right.
        """
        pos_loc = base_pos_w - env_origins if env_origins is not None else base_pos_w
        q_base = F.normalize(base_quat_wxyz, dim=-1)
        n = pos_loc.shape[0]
        if self.visual_dr is not None and self.visual_dr.cfg.has_cam_extrinsics_dr:
            off_pos = self._offset_pos + self.visual_dr.ext_pos_delta_m[:n]
            off_quat = F.normalize(
                quat_mul_wxyz(self._offset_quat.expand(n, 4), self.visual_dr.ext_quat_delta[:n]), dim=-1
            )
        else:
            off_pos = self._offset_pos.expand_as(pos_loc)
            off_quat = self._offset_quat.expand_as(q_base)
        cam_pos_m = pos_loc + quat_rotate_wxyz(q_base, off_pos)
        cam_q = F.normalize(quat_mul_wxyz(q_base, off_quat), dim=-1)

        self.data.pos_w = cam_pos_m + (env_origins if env_origins is not None else 0.0)
        self.data.quat_w = cam_q

        n = cam_pos_m.shape[0]
        f_rh = quat_rotate_wxyz(cam_q, self._basis_fwd.expand(n, 3))
        r_rh = quat_rotate_wxyz(cam_q, self._basis_rgt.expand(n, 3))
        u_rh = quat_rotate_wxyz(cam_q, self._basis_up.expand(n, 3))

        # The kernel rebuilds this OpenGL frame from (pitch, yaw, roll) degrees:
        # pitch is the elevation of forward, yaw the azimuth of forward, and
        # roll is read from the z components of right and up.
        fx, fy, fz = f_rh[:, 0], -f_rh[:, 1], f_rh[:, 2]
        rx, ry, rz = r_rh[:, 0], -r_rh[:, 1], r_rh[:, 2]
        uz = u_rh[:, 2]

        rad2deg = 180.0 / 3.141592653589793
        pitch = torch.asin(fz.clamp(-1.0, 1.0))
        yaw = torch.atan2(fy, fx)
        roll = torch.atan2(-rz, uz)
        # A vertical optical axis is the pole of that decomposition: forward has
        # no azimuth and right and up are horizontal, so yaw and roll would both
        # be read from vanishing vectors and the image would come out rotated by
        # an arbitrary angle. The kernel basis then depends on yaw + roll when
        # looking down and on roll - yaw when looking up; either angle is the
        # azimuth of right, which carries the roll the OpenGL frame asks for.
        vertical = torch.cos(pitch).abs() < _VERTICAL_AXIS_TOLERANCE
        pole_roll = torch.atan2(torch.where(fz < 0.0, -rx, rx), ry)
        pitch_deg = pitch * rad2deg
        yaw_deg = torch.where(vertical, torch.zeros_like(yaw), yaw) * rad2deg
        roll_deg = torch.where(vertical, pole_roll, roll) * rad2deg

        return torch.stack(
            [
                cam_pos_m[:, 0] * 100.0,
                -cam_pos_m[:, 1] * 100.0,
                cam_pos_m[:, 2] * 100.0,
                pitch_deg,
                yaw_deg,
                roll_deg,
            ],
            dim=-1,
        ).contiguous()

    @staticmethod
    def convert_rh_links_to_cuda(
        link_states_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convert right-handed meter poses to CUDA kernel coordinates."""
        pos_m = link_states_w[:, :, :3]
        if env_origins is not None:
            pos_m = pos_m - env_origins.unsqueeze(1)
        q_wxyz = F.normalize(link_states_w[:, :, 3:7], dim=-1)
        qw, qx, qy, qz = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
        return torch.stack(
            [
                pos_m[..., 0] * 100.0,
                -pos_m[..., 1] * 100.0,
                pos_m[..., 2] * 100.0,
                -qx,
                qy,
                -qz,
                qw,
            ],
            dim=-1,
        ).contiguous()

    def _apply_sensor_post_dr(self, clean_rgbd: torch.Tensor, stream: int) -> torch.Tensor:
        assert self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr
        n_cams = int(clean_rgbd.shape[0])
        assert self.out_obs_rgbd_f16 is not None
        obs_buf = self.out_obs_rgbd_f16[:n_cams]
        dr = self.visual_dr
        cfg_dr = dr.cfg
        en_photo = int(cfg_dr.enable_photometric_dr and dr.photo_params is not None)
        en_depth = int(cfg_dr.enable_depth_dr and dr.depth_params is not None)
        for s in range(0, n_cams, CUDA_MAX_GRID_Y):
            e = min(n_cams, s + CUDA_MAX_GRID_Y)
            err = self._fn_sensor_dr(
                clean_rgbd[s:e].data_ptr(),
                obs_buf[s:e].data_ptr(),
                dr.photo_params[s:e].data_ptr() if en_photo and dr.photo_params is not None else 0,
                dr.depth_params[s:e].data_ptr() if en_depth and dr.depth_params is not None else 0,
                dr.cam_base_seeds[s:e].data_ptr() if dr.cam_base_seeds is not None else 0,
                dr.cam_frame_indices[s:e].data_ptr() if dr.cam_frame_indices is not None else 0,
                e - s,
                self.W,
                self.H,
                en_photo,
                en_depth,
                int(cfg_dr.needs_halo_tile),
                s,
                int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF,
                int(dr.frame_idx) & 0xFFFFFFFF,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"UniRaster sensor post-DR CUDA kernel failed with cudaError_t={err}")
        dr.frame_idx += 1
        if dr.cam_frame_indices is not None:
            dr.cam_frame_indices[:n_cams].add_(1)
        return obs_buf

    def render_raw_cuda(
        self,
        cam_deg_gpu: torch.Tensor,
        lh_poses_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        cams_per_world: int | None = None,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        """Launch CUDA with `[N_cams, 6]` cameras and `[N_worlds, L, 7]` link poses."""
        n_cams = int(cam_deg_gpu.shape[0])
        assert n_cams <= self.num_envs, f"Requested n_cams={n_cams} > max_envs={self.num_envs}"
        k_cams = int(cams_per_world if cams_per_world is not None else self.cams_per_world)
        poses_buf: torch.Tensor
        if lh_poses_gpu is not None and self._has_user_dyn:
            has_dyn = True
            poses_buf = lh_poses_gpu.contiguous()
            v_cnt, t_cnt = self.V, self.T
        else:
            has_dyn = False
            poses_buf = self._dummy_lh_poses
            v_cnt, t_cnt = 0, 0

        if rgbd:
            out_buf = self.out_rgbd_f16[:n_cams]
        else:
            if self.out_rgb_u8 is None:
                self.out_rgb_u8 = torch.empty(
                    (self.num_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev
                )
            out_buf = self.out_rgb_u8[:n_cams]

        assert (
            self.v_pos is not None
            and self.v_nrm is not None
            and self.v_col is not None
            and self.v_link is not None
            and self.tris is not None
        ), "Static mesh tensors must be initialized before rendering"
        cam_ctg = cam_deg_gpu.contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        step = (
            max(k_cams, (self._scratch_cams // k_cams) * k_cams)
            if self._scratch_cams >= k_cams
            else self._scratch_cams
        )

        use_3d_dr = self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr
        dr = self.visual_dr if use_3d_dr else None
        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s, w_e = s // k_cams, (e + k_cams - 1) // k_cams
            poses_chunk = poses_buf[w_s:w_e] if has_dyn else poses_buf
            intr_ptr = (
                dr.cam_intrinsics[s:e].data_ptr() if (dr is not None and dr.cfg.has_cam_intrinsics_dr) else 0
            )
            lmat_ptr = (
                dr.link_mat_dr[w_s:w_e].data_ptr()
                if (dr is not None and has_dyn and dr.link_mat_dr is not None)
                else 0
            )
            wlgt_ptr = (
                dr.world_light_dr[w_s:w_e].data_ptr()
                if (dr is not None and has_dyn and dr.world_light_dr is not None)
                else 0
            )
            wtbl_ptr = (
                dr.world_table_dr[w_s:w_e].data_ptr()
                if (dr is not None and has_dyn and dr.world_table_dr is not None)
                else 0
            )
            err = self._fn_v4(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.probes_pos.data_ptr(),
                self.probes_rgb.data_ptr(),
                self.probes_rad.data_ptr(),
                self._rgb_texture,
                self._cubemap_handle,
                poses_chunk.data_ptr(),
                cam_ctg[s:e].data_ptr(),
                intr_ptr,
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                self.P,
                self.S,
                chunk_n,
                v_cnt,
                t_cnt,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                1 if self._tile_idx_u16 else 0,
                1 if self._has_tabletop else 0,
                float(self.cfg.fov_deg),
                float(self.cfg.exposure_scale),
                float(self.cfg.max_depth_m),
                int(self.cfg.contact_shadow),
                int(rgbd),
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"UniRaster SplitSpace CUDA kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return self._apply_sensor_post_dr(out_buf, stream)
        return out_buf

    def bake_fixed_bg_cache(
        self,
        cam_body_ids: torch.Tensor,
        cam_off_pos: torch.Tensor,
        cam_off_quat: torch.Tensor,
        cam_far_m: torch.Tensor,
        num_cameras: int,
    ) -> torch.Tensor:
        """Pre-synthesize exact FP16 RGB-D background tiles for fixed cameras once at bind_cameras."""
        assert (
            self.v_pos is not None
            and self.v_nrm is not None
            and self.v_col is not None
            and self.v_link is not None
            and self.tris is not None
        ), "Static mesh tensors must be initialized before baking fixed background"
        bg_buf = torch.empty((num_cameras, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        err = self._fn_fused(
            self.v_pos.data_ptr(),
            self.v_nrm.data_ptr(),
            self.v_col.data_ptr(),
            self.v_link.data_ptr(),
            self.tris.data_ptr(),
            self.probes_pos.data_ptr(),
            self.probes_rgb.data_ptr(),
            self.probes_rad.data_ptr(),
            self._rgb_texture,
            self._cubemap_handle,
            0,
            0,
            0,
            0,
            cam_body_ids.data_ptr(),
            cam_off_pos.data_ptr(),
            cam_off_quat.data_ptr(),
            cam_far_m.data_ptr(),
            self.cam_scratch.data_ptr(),
            0,
            self.pv_scratch.data_ptr(),
            self.tile_counts.data_ptr(),
            self.tile_lists.data_ptr(),
            bg_buf.data_ptr(),
            self.P,
            self.S,
            0,
            1,
            1,
            0,
            num_cameras,
            0,
            0,
            0,
            self.num_links,
            self.W,
            self.H,
            self._max_tile_tris,
            1 if self._tile_idx_u16 else 0,
            0,
            float(self.cfg.fov_deg),
            float(self.cfg.exposure_scale),
            int(self.cfg.contact_shadow),
            1,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"UniRaster fixed-bg bake CUDA kernel failed with cudaError_t={err}")
        return bg_buf

    def render_fused_batch(
        self,
        body_pos_w: torch.Tensor,
        body_quat_w: torch.Tensor,
        env_origins: torch.Tensor | None,
        cam_body_ids: torch.Tensor,
        cam_off_pos: torch.Tensor,
        cam_off_quat: torch.Tensor,
        cam_far_m: torch.Tensor,
        packed_poses_scratch: torch.Tensor,
        num_envs: int,
        num_cameras: int,
        *,
        fixed_bg_rgbd_f16: torch.Tensor | None = None,
        all_cameras_fixed: bool = False,
    ) -> torch.Tensor:
        """Fused single-stream GPU path: converts RH body poses + OpenGL cameras and renders RGB-D."""
        assert (
            self.v_pos is not None
            and self.v_nrm is not None
            and self.v_col is not None
            and self.v_link is not None
            and self.tris is not None
        ), "Static mesh tensors must be initialized before rendering"
        n_cams = num_envs * num_cameras
        out_buf = self.out_rgbd_f16[:n_cams]
        pos_ctg = body_pos_w if body_pos_w.is_contiguous() else body_pos_w.contiguous()
        quat_ctg = body_quat_w if body_quat_w.is_contiguous() else body_quat_w.contiguous()
        orig_ptr = 0
        if env_origins is not None:
            orig_ctg = env_origins if env_origins.is_contiguous() else env_origins.contiguous()
            orig_ptr = orig_ctg.data_ptr()
        v_cnt = self.V if self._has_user_dyn else 0
        t_cnt = self.T if self._has_user_dyn else 0
        num_bodies = int(pos_ctg.shape[1]) if pos_ctg.ndim >= 2 else 0
        bg_ptr = fixed_bg_rgbd_f16.data_ptr() if (all_cameras_fixed and fixed_bg_rgbd_f16 is not None) else 0
        all_fixed_flag = 1 if bg_ptr != 0 else 0
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        env_step = max(1, self._scratch_cams // max(1, num_cameras))
        for env_s in range(0, num_envs, env_step):
            env_e = min(num_envs, env_s + env_step)
            env_c = env_e - env_s
            cam_s = env_s * num_cameras
            cam_e = env_e * num_cameras
            err = self._fn_fused(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.probes_pos.data_ptr(),
                self.probes_rgb.data_ptr(),
                self.probes_rad.data_ptr(),
                self._rgb_texture,
                self._cubemap_handle,
                bg_ptr,
                pos_ctg.data_ptr(),
                quat_ctg.data_ptr(),
                orig_ptr,
                cam_body_ids.data_ptr(),
                cam_off_pos.data_ptr(),
                cam_off_quat.data_ptr(),
                cam_far_m.data_ptr(),
                self.cam_scratch.data_ptr(),
                packed_poses_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[cam_s:cam_e].data_ptr(),
                self.P,
                self.S,
                env_s,
                env_c,
                num_envs,
                num_bodies,
                num_cameras,
                all_fixed_flag,
                v_cnt,
                t_cnt,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                1 if self._tile_idx_u16 else 0,
                1 if self._has_tabletop else 0,
                float(self.cfg.fov_deg),
                float(self.cfg.exposure_scale),
                int(self.cfg.contact_shadow),
                1,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"UniRaster fused SplitSpace CUDA kernel failed with cudaError_t={err}")
        return out_buf

    def render_from_isaac_states(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        dynamic_link_states_w: torch.Tensor | None = None,
        preconverted_lh_poses: torch.Tensor | None = None,
        cams_per_world: int | None = None,
    ) -> torch.Tensor:
        """Render `[N_cams, H, W, 4]` FP16 RGB-D from right-handed meter poses."""
        cam_deg = self.convert_rh_cam_to_cuda_deg(base_pos_w, base_quat_wxyz, env_origins)
        lh_poses = None
        if self._has_user_dyn and preconverted_lh_poses is not None:
            lh_poses = preconverted_lh_poses
        elif self._has_user_dyn and dynamic_link_states_w is not None:
            w_origins = env_origins
            k_cams = int(cams_per_world if cams_per_world is not None else self.cams_per_world)
            if w_origins is not None and w_origins.shape[0] != dynamic_link_states_w.shape[0] and k_cams > 1:
                w_origins = w_origins[::k_cams]
            lh_poses = self.convert_rh_links_to_cuda(
                dynamic_link_states_w[:, : self.num_links, :7], w_origins
            )

        obs_buf = self.render_raw_cuda(
            cam_deg, lh_poses_gpu=lh_poses, rgbd=True, cams_per_world=cams_per_world
        )
        n_cams = int(cam_deg.shape[0])
        clean_buf = self.out_rgbd_f16[:n_cams]
        obs_rgb = obs_buf[..., :3]
        obs_depth = obs_buf[..., 3:4].clamp(0.0, float(self.cfg.max_depth_m))
        if obs_buf.data_ptr() == clean_buf.data_ptr():
            clean_rgb, clean_depth = obs_rgb, obs_depth
        else:
            clean_rgb = clean_buf[..., :3]
            clean_depth = clean_buf[..., 3:4].clamp(0.0, float(self.cfg.max_depth_m))
        self.data.output = {
            "rgb": obs_rgb,
            "distance_to_image_plane": obs_depth,
            "rgbd": obs_buf,
            "clean_rgb": clean_rgb,
            "clean_depth": clean_depth,
            "clean_rgbd": clean_buf,
        }
        return obs_buf

    def query_esdf_clearance_m(
        self,
        points_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.has_esdf or self.esdf_collider is None:
            raise RuntimeError("This scene capsule does not include a precomputed 3D-ESDF grid.")
        return self.esdf_collider.query_clearance_m(points_w, env_origins=env_origins)
