# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA compositor for dynamic meshes over pre-rendered G-buffers."""

from __future__ import annotations

import ctypes

import numpy as np
import torch

from ..ops.compiler import ensure_uniraster_cuda_lib
from .constants import CUDA_MAX_GRID_Y, MAX_TILE_TRIS, TILE_SZ
from .geometry import DynamicMeshRegistry


class GBufferSplitSpaceSensor:
    """Fuses pre-rendered background RGB-D with dynamic articulated meshes in GPU memory."""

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

        md = dynamic_meshes.build_dict()
        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.max_envs = int(max_envs)
        self.fov_deg = float(fov_deg)
        self.exposure_scale = float(exposure_scale)
        self.cams_per_world = max(1, int(cams_per_world))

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
                self.cams_per_world,
                (CUDA_MAX_GRID_Y // self.cams_per_world) * self.cams_per_world,
            )
            bytes_per_cam = max(
                1,
                num_tiles * MAX_TILE_TRIS * 4 + max(1, self.V) * 32 + num_tiles * 4 + 80,
            )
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

    def render(
        self,
        lh_poses_gpu: torch.Tensor,
        cam_deg_gpu: torch.Tensor,
        bg_indices_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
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
        if n_cams <= step:
            err = self._fn(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.bg_rgb.data_ptr(),
                self.bg_depth.data_ptr(),
                poses_ctg.data_ptr(),
                cam_ctg.data_ptr(),
                bg_idx.data_ptr(),
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf.data_ptr(),
                n_cams,
                self.V,
                self.T,
                self.num_links,
                self.W,
                self.H,
                self.fov_deg,
                self.exposure_scale,
                1 if rgbd else 0,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"UniRaster GBuffer CUDA kernel failed with cudaError_t={err}")
            return out_buf
        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            poses_chunk = poses_ctg[s // k_cams : (e + k_cams - 1) // k_cams]
            err = self._fn(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.bg_rgb.data_ptr(),
                self.bg_depth.data_ptr(),
                poses_chunk.data_ptr(),
                cam_ctg[s:e].data_ptr(),
                bg_idx[s:e].data_ptr(),
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                chunk_n,
                self.V,
                self.T,
                self.num_links,
                self.W,
                self.H,
                self.fov_deg,
                self.exposure_scale,
                1 if rgbd else 0,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"UniRaster GBuffer CUDA kernel failed with cudaError_t={err}")
        return out_buf
