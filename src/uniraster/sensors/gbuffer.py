# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""CUDA compositor for dynamic meshes over pre-rendered G-buffers."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import torch

from ..ops.compiler import ensure_uniraster_cuda_lib
from .constants import CUDA_MAX_GRID_Y, MAX_TILE_TRIS, TILE_SZ
from .geometry import DynamicMeshRegistry
from .visual_dr import VisualDRCfg, VisualDRController


class GBufferSplitSpaceSensor:
    """Fuse pre-rendered background RGB-D with dynamic meshes in GPU memory."""

    def __new__(
        cls,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        **kwargs: Any,
    ) -> GBufferSplitSpaceSensor:
        if cls is GBufferSplitSpaceSensor and str(device).lower().startswith("metal"):
            from .metal import MetalGBufferSplitSpaceSensor

            return object.__new__(MetalGBufferSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
    ) -> None:
        self.dev = torch.device(device)
        lib_path = ensure_uniraster_cuda_lib(self.dev)
        self.lib = ctypes.CDLL(str(lib_path))
        self._fn = self.lib.uniraster_cuda_render_gbuffer_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int
        self._fn_dr = self.lib.uniraster_cuda_render_gbuffer_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 18
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int
        self._fn_sensor_dr = self.lib.uniraster_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 7 + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        md = dynamic_meshes.build_dict()
        self.link_names = list(dynamic_meshes.link_names)
        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.max_envs = int(max_envs)
        self.fov_deg = float(fov_deg)
        self.exposure_scale = float(exposure_scale)
        self.cams_per_world = max(1, int(cams_per_world))
        self.num_worlds = max(1, (self.max_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.max_depth_m = float(max_depth_m)

        with torch.cuda.device(self.dev):
            self.bg_rgb = torch.as_tensor(bg_rgb_u8, dtype=torch.uint8, device=self.dev).contiguous()
            self.bg_depth = torch.as_tensor(bg_depth_cm, dtype=torch.float32, device=self.dev).contiguous()
            assert self.bg_rgb.ndim == 4 and self.bg_rgb.shape[-1] == 3
            self.H = int(self.bg_rgb.shape[1])
            self.W = int(self.bg_rgb.shape[2])
            self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
            self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
            self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
            self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
            self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y
            max_safe_grid_y = max(
                self.cams_per_world, (CUDA_MAX_GRID_Y // self.cams_per_world) * self.cams_per_world
            )
            bytes_per_cam = max(1, num_tiles * MAX_TILE_TRIS * 4 + max(1, self.V) * 32 + num_tiles * 4 + 80)
            try:
                free_bytes, _ = torch.cuda.mem_get_info(self.dev)
                out_bytes = self.max_envs * self.H * self.W * 8
                budget_bytes = max(256 * 1024 * 1024, int((free_bytes - out_bytes) * 0.45))
                vram_cap = max(self.cams_per_world, budget_bytes // bytes_per_cam)
            except Exception:
                vram_cap = 8192
            target_cams = min(self.max_envs, vram_cap, max_safe_grid_y)
            self._scratch_cams = min(
                self.max_envs,
                max(self.cams_per_world, (target_cams // self.cams_per_world) * self.cams_per_world),
            )
            self.bg_indices = torch.zeros((self.max_envs,), dtype=torch.int32, device=self.dev)
            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty(
                (self._scratch_cams, max(1, self.V), 8), dtype=torch.float32, device=self.dev
            )
            self.tile_counts = torch.empty(
                (self._scratch_cams * num_tiles,), dtype=torch.int32, device=self.dev
            )
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * MAX_TILE_TRIS,), dtype=torch.int32, device=self.dev
            )
            self.out_rgb_u8 = torch.empty(
                (self.max_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev
            )
            self.out_rgbd_f16 = torch.empty(
                (self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
            )
            self.out_obs_rgbd_f16: torch.Tensor | None = None
            self.visual_dr: VisualDRController | None = None
            if visual_dr is not None and visual_dr.enabled:
                self.visual_dr = VisualDRController(
                    cfg=visual_dr,
                    num_cams=self.max_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=self.fov_deg,
                    max_depth_m=self.max_depth_m,
                    device=self.dev,
                    allow_cam_geom_dr=False,
                )
                if visual_dr.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty_like(self.out_rgbd_f16)

    def reset(self, env_ids: Any = None, seed: int | None = None, *, cam_ids: Any = None) -> None:
        if self.visual_dr is not None:
            self.visual_dr.reset(env_ids=env_ids, seed=seed, cam_ids=cam_ids)

    def _apply_sensor_post_dr(self, clean: torch.Tensor, stream: int) -> torch.Tensor:
        assert self.visual_dr is not None and self.out_obs_rgbd_f16 is not None
        dr = self.visual_dr
        n_cams = int(clean.shape[0])
        obs = self.out_obs_rgbd_f16[:n_cams]
        en_photo = int(dr.cfg.enable_photometric_dr and dr.photo_params is not None)
        en_depth = int(dr.cfg.enable_depth_dr and dr.depth_params is not None)
        for s in range(0, n_cams, CUDA_MAX_GRID_Y):
            e = min(n_cams, s + CUDA_MAX_GRID_Y)
            err = self._fn_sensor_dr(
                clean[s:e].data_ptr(),
                obs[s:e].data_ptr(),
                dr.photo_params[s:e].data_ptr() if en_photo and dr.photo_params is not None else 0,
                dr.depth_params[s:e].data_ptr() if en_depth and dr.depth_params is not None else 0,
                dr.cam_base_seeds[s:e].data_ptr() if dr.cam_base_seeds is not None else 0,
                dr.cam_frame_indices[s:e].data_ptr() if dr.cam_frame_indices is not None else 0,
                e - s,
                self.W,
                self.H,
                en_photo,
                en_depth,
                int(dr.cfg.needs_halo_tile),
                s,
                int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF,
                int(dr.frame_idx) & 0xFFFFFFFF,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"UniRaster GBuffer sensor DR CUDA kernel failed with cudaError_t={err}")
        dr.frame_idx += 1
        if dr.cam_frame_indices is not None:
            dr.cam_frame_indices[:n_cams].add_(1)
        return obs

    def render(
        self,
        lh_poses_gpu: torch.Tensor,
        cam_deg_gpu: torch.Tensor,
        bg_indices_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        n_cams = int(cam_deg_gpu.shape[0])
        assert n_cams <= self.max_envs
        bg_idx = bg_indices_gpu.contiguous() if bg_indices_gpu is not None else self.bg_indices[:n_cams]
        out_buf = self.out_rgbd_f16[:n_cams] if rgbd else self.out_rgb_u8[:n_cams]
        poses_ctg = lh_poses_gpu.contiguous()
        cam_ctg = cam_deg_gpu.contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        k_cams = self.cams_per_world
        step = (
            max(k_cams, (self._scratch_cams // k_cams) * k_cams)
            if self._scratch_cams >= k_cams
            else self._scratch_cams
        )
        use_3d_dr = self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr
        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            w_s, w_e = s // k_cams, (e + k_cams - 1) // k_cams
            common = (
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.bg_rgb.data_ptr(),
                self.bg_depth.data_ptr(),
                poses_ctg[w_s:w_e].data_ptr(),
                cam_ctg[s:e].data_ptr(),
                bg_idx[s:e].data_ptr(),
            )
            tail = (
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                e - s,
                self.V,
                self.T,
                self.num_links,
                self.W,
                self.H,
                self.fov_deg,
                self.exposure_scale,
                int(rgbd),
                k_cams,
                stream,
            )
            if use_3d_dr:
                dr = self.visual_dr
                assert dr is not None
                err = self._fn_dr(
                    *common,
                    dr.link_mat_dr[w_s:w_e].data_ptr() if dr.link_mat_dr is not None else 0,
                    dr.world_light_dr[w_s:w_e].data_ptr() if dr.world_light_dr is not None else 0,
                    dr.world_table_dr[w_s:w_e].data_ptr() if dr.world_table_dr is not None else 0,
                    *tail,
                )
            else:
                err = self._fn(*common, *tail)
            if err != 0:
                raise RuntimeError(f"UniRaster GBuffer CUDA kernel failed with cudaError_t={err}")
        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return self._apply_sensor_post_dr(out_buf, stream)
        return out_buf
