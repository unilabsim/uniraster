# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Native Metal SplitSpace sensors for macOS and CPU-side simulators.

MuJoCo remains on the CPU. NumPy poses are copied into shared Metal buffers and
synchronous RGB-D results are exposed as NumPy-backed, zero-copy CPU torch tensors.
The native backend uses Metal compute directly and does not require a window,
OpenGL/EGL, CUDA, or PyTorch MPS allocator internals.
"""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F

from ..ops.compiler import ensure_uniraster_metal_lib, get_metal_source_dir
from ..ops.esdf import ESDFCollider
from .config import CameraDataCompat, SplitSpaceCameraCfg
from .gbuffer import GBufferSplitSpaceSensor
from .geometry import DynamicMeshRegistry
from .lightfield import SplitSpaceSensor
from .visual_dr import VisualDRCfg, VisualDRController


def _np_array(value: Any, dtype: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu").contiguous().numpy()
    return np.ascontiguousarray(value, dtype=dtype)


def _ptr(array: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(array.ctypes.data)


def _aligned_array(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Allocate page-aligned, padded CPU memory suitable for a no-copy Metal buffer."""
    page = int(os.sysconf("SC_PAGE_SIZE"))
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    storage = np.empty(nbytes + 2 * page, dtype=np.uint8)
    offset = (-storage.ctypes.data) % page
    return np.ndarray(shape, dtype=dtype, buffer=storage, offset=offset)


def _aligned_scene_array(value: Any, dtype: Any) -> np.ndarray:
    """Retain our padded shared arrays; copy other inputs into no-copy-compatible storage."""
    array = _np_array(value, dtype)
    page = int(os.sysconf("SC_PAGE_SIZE"))
    storage = array.base
    padded_nbytes = (array.nbytes + page - 1) // page * page
    if (
        array.ctypes.data % page == 0
        and isinstance(storage, np.ndarray)
        and storage.dtype == np.uint8
        and storage.ndim == 1
        and storage.ctypes.data <= array.ctypes.data
        and array.ctypes.data + padded_nbytes <= storage.ctypes.data + storage.nbytes
    ):
        return array
    aligned = _aligned_array(array.shape, dtype)
    aligned[...] = array
    return aligned


def _apply_metal_sensor_post_dr(sensor: Any, clean: np.ndarray, n_cams: int) -> torch.Tensor:
    """Run native sensor post-DR for either Metal sensor without overriding CUDA-only signatures."""
    assert sensor.visual_dr is not None and sensor.out_obs_rgbd_np is not None
    dr = sensor.visual_dr
    obs = sensor.out_obs_rgbd_np[:n_cams]
    en_photo = int(dr.cfg.enable_photometric_dr and dr.photo_params is not None)
    en_depth = int(dr.cfg.enable_depth_dr and dr.depth_params is not None)
    photo = (
        _np_array(dr.photo_params[:n_cams], np.float32) if en_photo and dr.photo_params is not None else None
    )
    depth = (
        _np_array(dr.depth_params[:n_cams], np.float32) if en_depth and dr.depth_params is not None else None
    )
    seeds = _np_array(dr.cam_base_seeds[:n_cams], np.uint64) if dr.cam_base_seeds is not None else None
    frames = _np_array(dr.cam_frame_indices[:n_cams], np.uint32) if dr.cam_frame_indices is not None else None
    with sensor._lock:
        rc = sensor._native.lib.uniraster_metal_apply_sensor_dr_batch(
            sensor._native.handle,
            _ptr(clean),
            _ptr(obs),
            _ptr(photo) if photo is not None else None,
            _ptr(depth) if depth is not None else None,
            _ptr(seeds) if seeds is not None else None,
            _ptr(frames) if frames is not None else None,
            n_cams,
            sensor.W,
            sensor.H,
            en_photo,
            en_depth,
            0,
            int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF,
            int(dr.frame_idx) & 0xFFFFFFFF,
        )
        sensor._native.check(rc, "sensor post-DR")
    dr.frame_idx += 1
    if dr.cam_frame_indices is not None:
        dr.cam_frame_indices[:n_cams].add_(1)
    return torch.from_numpy(obs)


class _MetalNative:
    """Owns the C++ renderer and declares the stable C ABI in one place."""

    def __init__(self) -> None:
        self.lib_path = ensure_uniraster_metal_lib()
        self.lib = ctypes.CDLL(str(self.lib_path.resolve()))
        self.lib.uniraster_metal_create.argtypes = [ctypes.c_char_p]
        self.lib.uniraster_metal_create.restype = ctypes.c_void_p
        self.lib.uniraster_metal_destroy.argtypes = [ctypes.c_void_p]
        self.lib.uniraster_metal_destroy.restype = None
        self.lib.uniraster_metal_last_error.argtypes = [ctypes.c_void_p]
        self.lib.uniraster_metal_last_error.restype = ctypes.c_char_p
        self.lib.uniraster_metal_device_name.argtypes = [ctypes.c_void_p]
        self.lib.uniraster_metal_device_name.restype = ctypes.c_char_p
        self.lib.uniraster_metal_last_gpu_time_ms.argtypes = [ctypes.c_void_p]
        self.lib.uniraster_metal_last_gpu_time_ms.restype = ctypes.c_double
        self.lib.uniraster_metal_recommended_working_set.argtypes = [ctypes.c_void_p]
        self.lib.uniraster_metal_recommended_working_set.restype = ctypes.c_uint64
        self.lib.uniraster_metal_kernel_version.argtypes = []
        self.lib.uniraster_metal_kernel_version.restype = ctypes.c_int
        self.lib.uniraster_metal_render_lightfield_batch.argtypes = (
            [ctypes.c_void_p] * 12
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        )
        self.lib.uniraster_metal_render_lightfield_batch.restype = ctypes.c_int
        self.lib.uniraster_metal_render_gbuffer_batch.argtypes = (
            [ctypes.c_void_p] * 12
            + [ctypes.c_int] * 7
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        )
        self.lib.uniraster_metal_render_gbuffer_batch.restype = ctypes.c_int
        self.lib.uniraster_metal_render_lightfield_dr_batch.argtypes = (
            [ctypes.c_void_p] * 16
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        )
        self.lib.uniraster_metal_render_lightfield_dr_batch.restype = ctypes.c_int
        self.lib.uniraster_metal_render_gbuffer_dr_batch.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 7
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        )
        self.lib.uniraster_metal_render_gbuffer_dr_batch.restype = ctypes.c_int
        self.lib.uniraster_metal_apply_sensor_dr_batch.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_uint64, ctypes.c_uint32]
        )
        self.lib.uniraster_metal_apply_sensor_dr_batch.restype = ctypes.c_int

        shader_path = get_metal_source_dir() / "splitspace_kernels.metal"
        self.handle = self.lib.uniraster_metal_create(str(shader_path.resolve()).encode("utf-8"))
        if not self.handle:
            raise RuntimeError("Could not create the native Metal renderer.")
        error = self.last_error
        if error:
            message = error
            self.close()
            raise RuntimeError(message)

    @property
    def last_error(self) -> str:
        if not getattr(self, "handle", None):
            return "Invalid Metal renderer handle."
        raw = self.lib.uniraster_metal_last_error(self.handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    @property
    def device_name(self) -> str:
        raw = self.lib.uniraster_metal_device_name(self.handle)
        return raw.decode("utf-8", errors="replace") if raw else "Unknown Metal device"

    @property
    def last_gpu_time_ms(self) -> float:
        """GPU command-buffer duration, excluding CPU setup and output readback."""
        return float(self.lib.uniraster_metal_last_gpu_time_ms(self.handle))

    @property
    def recommended_working_set(self) -> int:
        return int(self.lib.uniraster_metal_recommended_working_set(self.handle))

    def check(self, rc: int, operation: str) -> None:
        if rc != 0:
            raise RuntimeError(f"UniRaster Metal {operation} failed ({rc}): {self.last_error}")

    def close(self) -> None:
        handle = getattr(self, "handle", None)
        if handle:
            self.lib.uniraster_metal_destroy(handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - destructors must not raise during interpreter shutdown
            return


class MetalSplitSpaceSensor(SplitSpaceSensor):
    """Metal implementation of the standalone spherical light-field RGB-D sensor.

    The public pose and image API matches :class:`SplitSpaceSensor`. Unlike CUDA,
    results are synchronous CPU tensors backed by NumPy because MuJoCo state is
    already CPU-resident; rendering itself still executes on the Metal GPU.
    """

    backend = "metal"

    def __init__(
        self,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "metal",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.cams_per_world = max(1, int(cfg.cams_per_world))
        self.num_worlds = max(1, (self.num_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.dev = torch.device("cpu")
        self._native = _MetalNative()
        self._lock = threading.Lock()
        self.device_name = self._native.device_name

        self._has_user_dyn = dynamic_meshes is not None and dynamic_meshes.num_links > 0
        reg = dynamic_meshes if dynamic_meshes is not None else DynamicMeshRegistry()
        md = reg.build_dict()
        self.link_names = list(reg.link_names)
        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.W = int(cfg.width)
        self.H = int(cfg.height)

        if shared_scene_tensors is None:
            with np.load(Path(cfg.capsule_path), allow_pickle=False) as cap:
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
                self.has_esdf = "esdf_m" in cap.files and "esdf_bounds_m" in cap.files
                self.esdf_collider: ESDFCollider | None = (
                    ESDFCollider(cap["esdf_m"], cap["esdf_bounds_m"], device="cpu") if self.has_esdf else None
                )
                shared_scene_tensors = {"probes_pos": p_pos_cm, "probes_rgb": p_rgb, "probes_rad": p_rad_cm}

        self.probes_pos = _aligned_scene_array(shared_scene_tensors["probes_pos"], np.float32)
        self.probes_rgb = _aligned_scene_array(shared_scene_tensors["probes_rgb"], np.uint8)
        self.probes_rad = _aligned_scene_array(shared_scene_tensors["probes_rad"], np.float32)
        if "esdf_collider" in shared_scene_tensors and shared_scene_tensors["esdf_collider"] is not None:
            self.esdf_collider = shared_scene_tensors["esdf_collider"]
            self.has_esdf = True
        elif not hasattr(self, "esdf_collider"):
            self.esdf_collider = None
            self.has_esdf = False

        self.v_pos = _np_array(shared_scene_tensors.get("v_pos", md["v_pos"]), np.float32)
        self.v_nrm = _np_array(shared_scene_tensors.get("v_nrm", md["v_nrm"]), np.float32)
        self.v_col = _np_array(shared_scene_tensors.get("v_col", md["v_col"]), np.float32)
        self.v_link = _np_array(shared_scene_tensors.get("v_link", md["v_link"]), np.int32)
        self.tris = _np_array(shared_scene_tensors.get("tris", md["tris"]), np.int32)
        self.P = int(self.probes_pos.shape[0])
        self.S = int(self.probes_rgb.shape[2])
        if self.probes_rgb.shape != (self.P, 6, self.S, self.S, 3):
            raise ValueError(f"Invalid Metal probe RGB shape: {self.probes_rgb.shape}")
        if self.probes_rad.shape != (self.P, 6, self.S, self.S):
            raise ValueError(f"Invalid Metal probe depth shape: {self.probes_rad.shape}")

        self._offset_pos = torch.tensor(cfg.offset_pos, dtype=torch.float32).view(1, 3)
        oq = torch.tensor(cfg.offset_quat_wxyz, dtype=torch.float32)
        self._offset_quat = F.normalize(oq, dim=0).view(1, 4)
        self._basis_fwd = torch.tensor([[0.0, 0.0, -1.0]])
        self._basis_rgt = torch.tensor([[1.0, 0.0, 0.0]])
        self._basis_up = torch.tensor([[0.0, 1.0, 0.0]])

        self._dummy_lh_poses = torch.zeros((self.num_worlds, self.num_links, 7), dtype=torch.float32)
        self._dummy_lh_poses[:, :, 2] = -999999.0
        self._dummy_lh_poses[:, :, 6] = 1.0
        self.out_rgbd_np = _aligned_array((self.num_envs, self.H, self.W, 4), np.float16)
        self.out_rgbd_f16 = torch.from_numpy(self.out_rgbd_np)
        self.out_obs_rgbd_np: np.ndarray | None = None
        self.out_obs_rgbd_f16: torch.Tensor | None = None
        self.out_rgb_u8_np: np.ndarray | None = None
        self.data = CameraDataCompat(
            output={},
            pos_w=torch.zeros((self.num_envs, 3), dtype=torch.float32),
            quat_w=torch.zeros((self.num_envs, 4), dtype=torch.float32),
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
                self.out_obs_rgbd_np = _aligned_array((self.num_envs, self.H, self.W, 4), np.float16)
                self.out_obs_rgbd_f16 = torch.from_numpy(self.out_obs_rgbd_np)
            self._sync_camera_data_intrinsics()

    @property
    def device(self) -> str:
        return "metal"

    def export_shared_tensors(self) -> dict[str, Any]:
        return {
            "probes_pos": self.probes_pos,
            "probes_rgb": self.probes_rgb,
            "probes_rad": self.probes_rad,
            "esdf_collider": self.esdf_collider,
            "v_pos": self.v_pos,
            "v_nrm": self.v_nrm,
            "v_col": self.v_col,
            "v_link": self.v_link,
            "tris": self.tris,
        }

    def render_raw_metal(
        self,
        cam_deg_gpu: torch.Tensor | np.ndarray,
        lh_poses_gpu: torch.Tensor | np.ndarray | None = None,
        rgbd: bool = True,
        cams_per_world: int | None = None,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        """Runs Metal compute with `[N,6]` cameras and optional `[N/K,L,7]` LH poses."""
        cam_np = _np_array(cam_deg_gpu, np.float32).reshape(-1, 6)
        n_cams = int(cam_np.shape[0])
        if n_cams > self.num_envs:
            raise ValueError(f"Requested n_cams={n_cams} > max_envs={self.num_envs}")
        k_cams = max(1, int(cams_per_world if cams_per_world is not None else self.cams_per_world))
        has_dyn = self._has_user_dyn and lh_poses_gpu is not None
        expected_worlds = (n_cams + k_cams - 1) // k_cams
        poses_np = _np_array(lh_poses_gpu if has_dyn else self._dummy_lh_poses[:expected_worlds], np.float32)
        if poses_np.shape != (expected_worlds, self.num_links, 7):
            raise ValueError(f"Expected poses {(expected_worlds, self.num_links, 7)}, got {poses_np.shape}")

        if rgbd:
            out_np = self.out_rgbd_np[:n_cams]
        else:
            if self.out_rgb_u8_np is None:
                self.out_rgb_u8_np = _aligned_array((self.num_envs, self.H, self.W, 3), np.uint8)
            out_np = self.out_rgb_u8_np[:n_cams]

        with self._lock:
            common = (
                self._native.handle,
                _ptr(self.v_pos),
                _ptr(self.v_nrm),
                _ptr(self.v_col),
                _ptr(self.v_link),
                _ptr(self.tris),
                _ptr(self.probes_pos),
                _ptr(self.probes_rgb),
                _ptr(self.probes_rad),
                _ptr(poses_np),
                _ptr(cam_np),
            )
            tail = (
                _ptr(out_np),
                self.P,
                self.S,
                n_cams,
                self.V if has_dyn else 0,
                self.T if has_dyn else 0,
                self.num_links,
                self.W,
                self.H,
                float(self.cfg.fov_deg),
                float(self.cfg.exposure_scale),
                int(self.cfg.contact_shadow),
                int(rgbd),
                k_cams,
            )
            use_3d_dr = self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr
            if use_3d_dr:
                dr = self.visual_dr
                assert dr is not None
                intr = _np_array(dr.cam_intrinsics[:n_cams], np.float32)
                link = (
                    _np_array(dr.link_mat_dr, np.float32) if has_dyn and dr.link_mat_dr is not None else None
                )
                light = (
                    _np_array(dr.world_light_dr, np.float32)
                    if has_dyn and dr.world_light_dr is not None
                    else None
                )
                table = (
                    _np_array(dr.world_table_dr, np.float32)
                    if has_dyn and dr.world_table_dr is not None
                    else None
                )
                rc = self._native.lib.uniraster_metal_render_lightfield_dr_batch(
                    *common,
                    _ptr(intr) if dr.cfg.has_cam_intrinsics_dr else None,
                    _ptr(link) if link is not None else None,
                    _ptr(light) if light is not None else None,
                    _ptr(table) if table is not None else None,
                    *tail,
                )
            else:
                rc = self._native.lib.uniraster_metal_render_lightfield_batch(*common, *tail)
            self._native.check(rc, "lightfield render")
        result = torch.from_numpy(out_np)
        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return _apply_metal_sensor_post_dr(self, out_np, n_cams)
        return result

    # Existing callers use this name; dispatch goes to Metal on this subclass.
    render_raw_cuda = render_raw_metal

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class MetalGBufferSplitSpaceSensor(GBufferSplitSpaceSensor):
    """Metal dynamic-mesh compositor over CPU-resident background RGB/depth buffers."""

    backend = "metal"

    def __init__(
        self,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "metal",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
    ) -> None:
        self.dev = torch.device("cpu")
        self._native = _MetalNative()
        self._lock = threading.Lock()
        self.device_name = self._native.device_name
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
        self.bg_rgb = _np_array(bg_rgb_u8, np.uint8)
        self.bg_depth = _np_array(bg_depth_cm, np.float32)
        if self.bg_rgb.ndim != 4 or self.bg_rgb.shape[-1] != 3:
            raise ValueError(f"Expected background RGB [B,H,W,3], got {self.bg_rgb.shape}")
        self.B = int(self.bg_rgb.shape[0])
        self.H = int(self.bg_rgb.shape[1])
        self.W = int(self.bg_rgb.shape[2])
        if self.bg_depth.shape != (self.B, self.H, self.W):
            raise ValueError(
                f"Expected background depth {(self.B, self.H, self.W)}, got {self.bg_depth.shape}"
            )
        self.v_pos = _np_array(md["v_pos"], np.float32)
        self.v_nrm = _np_array(md["v_nrm"], np.float32)
        self.v_col = _np_array(md["v_col"], np.float32)
        self.v_link = _np_array(md["v_link"], np.int32)
        self.tris = _np_array(md["tris"], np.int32)
        self.bg_indices = np.zeros((self.max_envs,), dtype=np.int32)
        self.out_rgb_u8_np = _aligned_array((self.max_envs, self.H, self.W, 3), np.uint8)
        self.out_rgbd_np = _aligned_array((self.max_envs, self.H, self.W, 4), np.float16)
        self.out_obs_rgbd_np: np.ndarray | None = None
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
                self.out_obs_rgbd_np = _aligned_array((self.max_envs, self.H, self.W, 4), np.float16)

    def render(
        self,
        lh_poses_gpu: torch.Tensor | np.ndarray,
        cam_deg_gpu: torch.Tensor | np.ndarray,
        bg_indices_gpu: torch.Tensor | np.ndarray | None = None,
        rgbd: bool = True,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        cam_np = _np_array(cam_deg_gpu, np.float32).reshape(-1, 6)
        poses_np = _np_array(lh_poses_gpu, np.float32)
        n_cams = int(cam_np.shape[0])
        if n_cams > self.max_envs:
            raise ValueError(f"Requested n_cams={n_cams} > max_envs={self.max_envs}")
        expected_worlds = (n_cams + self.cams_per_world - 1) // self.cams_per_world
        if poses_np.shape != (expected_worlds, self.num_links, 7):
            raise ValueError(f"Expected poses {(expected_worlds, self.num_links, 7)}, got {poses_np.shape}")
        bg_idx_np = (
            _np_array(bg_indices_gpu, np.int32).reshape(-1)
            if bg_indices_gpu is not None
            else self.bg_indices[:n_cams]
        )
        if len(bg_idx_np) != n_cams or np.any(bg_idx_np < 0) or np.any(bg_idx_np >= self.B):
            raise ValueError("Background indices must contain N values in [0, B).")
        out_np = self.out_rgbd_np[:n_cams] if rgbd else self.out_rgb_u8_np[:n_cams]
        with self._lock:
            common = (
                self._native.handle,
                _ptr(self.v_pos),
                _ptr(self.v_nrm),
                _ptr(self.v_col),
                _ptr(self.v_link),
                _ptr(self.tris),
                _ptr(self.bg_rgb),
                _ptr(self.bg_depth),
                _ptr(poses_np),
                _ptr(cam_np),
                _ptr(bg_idx_np),
            )
            tail = (
                _ptr(out_np),
                n_cams,
                self.B,
                self.V,
                self.T,
                self.num_links,
                self.W,
                self.H,
                self.fov_deg,
                self.exposure_scale,
                int(rgbd),
                self.cams_per_world,
            )
            use_3d_dr = self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr
            if use_3d_dr:
                dr = self.visual_dr
                assert dr is not None
                link = _np_array(dr.link_mat_dr, np.float32) if dr.link_mat_dr is not None else None
                light = _np_array(dr.world_light_dr, np.float32) if dr.world_light_dr is not None else None
                table = _np_array(dr.world_table_dr, np.float32) if dr.world_table_dr is not None else None
                rc = self._native.lib.uniraster_metal_render_gbuffer_dr_batch(
                    *common,
                    _ptr(link) if link is not None else None,
                    _ptr(light) if light is not None else None,
                    _ptr(table) if table is not None else None,
                    *tail,
                )
            else:
                rc = self._native.lib.uniraster_metal_render_gbuffer_batch(*common, *tail)
            self._native.check(rc, "G-buffer render")
        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return _apply_metal_sensor_post_dr(self, out_np, n_cams)
        return torch.from_numpy(out_np)

    def reset(self, env_ids: Any = None, seed: int | None = None, *, cam_ids: Any = None) -> None:
        if self.visual_dr is not None:
            self.visual_dr.reset(env_ids=env_ids, seed=seed, cam_ids=cam_ids)

    def close(self) -> None:
        self._native.close()
