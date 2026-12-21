# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Vectorized GPU Visual Domain Randomization (Visual DR) for Pixel-E2E Sim-to-Real Training.

Architecture:
  1. 3D Geometric & Material DR (evaluated inside SplitSpace render kernels on `reset(env_ids)`):
     - Per-camera episode-constant mounting extrinsics & pinhole intrinsics (`FOV`, `cx`, `cy`) [Mode B]
     - Per-world dynamic link albedo tint / full RGB override & roughness jitter (`[N_worlds, L, 4]`)
     - Per-world 3D procedural tabletop material family & palette randomization (`[N_worlds, 8]`)
     - Per-world dynamic key-light direction & exposure jitter (`[N_worlds, 4]`)
  2. Decoupled Single-Pass Fused Sensor Observation DR (`uniraster_*_apply_sensor_dr_batch`):
     - Reads clean geometric FP16 RGB-D once and writes degraded sensor observation into a separate
       `obs_rgbd` tensor so downstream privileged critics, collision checks, and visibility oracles
       always retain pristine ground-truth `clean_rgbd` and `clean_depth`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


def _rpy_deg_to_quat_wxyz(rpy_deg: torch.Tensor) -> torch.Tensor:
    """Converts `[..., 3]` `(roll, pitch, yaw)` in degrees to unit `[..., 4]` `(w, x, y, z)` quaternions."""
    half_rad = rpy_deg * (math.pi / 360.0)
    hr, hp, hy = half_rad[..., 0], half_rad[..., 1], half_rad[..., 2]
    cr, sr = torch.cos(hr), torch.sin(hr)
    cp, sp = torch.cos(hp), torch.sin(hp)
    cy, sy = torch.cos(hy), torch.sin(hy)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return F.normalize(torch.stack([qw, qx, qy, qz], dim=-1), dim=-1)


def _derive_cam_seeds(seed_val: int, cam_indices: torch.Tensor) -> torch.Tensor:
    """Derives deterministic 64-bit per-camera RNG base seeds from `seed_val` and global `cam_indices`."""
    z = (int(seed_val) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF
    c = cam_indices.to(dtype=torch.int64)
    return (c * 1099511628211 + 1469598103934665603) ^ z


@dataclass
class VisualDRCfg:
    """Configuration for GPU-vectorized Visual Domain Randomization.

    All randomization is disabled when `enabled=False` (default), preserving the original
    native fast path and bit-exact parity with unrandomized SplitSpace rendering.
    """

    enabled: bool = False
    seed: int = 42

    # 1. Episode-constant Camera Extrinsics & Intrinsics DR (Mode B 360-deg LightField)
    extrinsics_pos_jitter_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    extrinsics_rpy_jitter_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fov_jitter_deg: float = 0.0
    principal_point_jitter_px: tuple[float, float] = (0.0, 0.0)

    # 2. Episode-constant 3D Dynamic Link, Key-Light & Procedural Tabletop Material DR
    enable_link_material_dr: bool = False
    link_tint_range: tuple[float, float] = (0.85, 1.15)
    full_color_link_indices: tuple[int, ...] = ()
    full_color_link_names: tuple[str, ...] = ()
    full_color_rgb_range: tuple[float, float] = (0.08, 0.95)
    link_roughness_jitter: float = 0.15

    key_light_dir_jitter_deg: float = 0.0
    key_light_exposure_range: tuple[float, float] = (1.0, 1.0)

    enable_tabletop_dr: bool = False
    tabletop_styles: tuple[int, ...] = (0, 1, 2, 3)  # 0=wood, 1=matte_pad, 2=checkerboard, 3=terrazzo
    tabletop_color_range: tuple[float, float] = (0.24, 0.86)
    tabletop_scale_range: tuple[float, float] = (0.72, 1.40)
    tabletop_contrast_range: tuple[float, float] = (0.35, 1.10)

    # 3. Decoupled Photometric Sensor Observation DR (separate `obs_rgbd` buffer)
    enable_photometric_dr: bool = False
    exposure_gain_range: tuple[float, float] = (0.82, 1.20)
    white_balance_jitter: float = 0.12
    brightness_jitter: float = 0.04
    contrast_range: tuple[float, float] = (0.85, 1.18)
    gamma_range: tuple[float, float] = (0.86, 1.16)
    saturation_range: tuple[float, float] = (0.75, 1.25)
    hue_jitter_deg: float = 10.0
    blur_range: tuple[float, float] = (0.0, 0.0)
    vignette_range: tuple[float, float] = (0.0, 0.22)
    rgb_shot_noise_std: float = 0.015
    rgb_read_noise_std: float = 0.008

    # 4. Parameterized Stereo / Structured-Light Depth Sensor Noise & Dropout Model
    enable_depth_dr: bool = False
    depth_randomize_strength: bool = True  # Sample per-episode noise/dropout severity in [0, max] on reset()
    depth_min_m: float = 0.15
    depth_max_m: float = 25.0
    depth_noise_base_m: float = 0.002
    depth_noise_quad_m: float = 0.0025
    depth_edge_grad_thresh: float = 0.06
    depth_edge_dropout_prob: float = 0.50
    depth_patch_dropout_prob: float = 0.015
    depth_quant_step_m: float = 0.001

    @property
    def has_cam_extrinsics_dr(self) -> bool:
        return self.enabled and (
            any(abs(v) > 0.0 for v in self.extrinsics_pos_jitter_m)
            or any(abs(v) > 0.0 for v in self.extrinsics_rpy_jitter_deg)
        )

    @property
    def has_cam_intrinsics_dr(self) -> bool:
        return self.enabled and (
            abs(self.fov_jitter_deg) > 0.0 or any(abs(v) > 0.0 for v in self.principal_point_jitter_px)
        )

    @property
    def has_key_light_dr(self) -> bool:
        return self.enabled and (
            abs(self.key_light_dir_jitter_deg) > 0.0 or self.key_light_exposure_range != (1.0, 1.0)
        )

    @property
    def has_kernel_3d_dr(self) -> bool:
        return self.enabled and (
            self.has_cam_intrinsics_dr
            or self.enable_link_material_dr
            or self.has_key_light_dr
            or self.enable_tabletop_dr
        )

    @property
    def has_sensor_post_dr(self) -> bool:
        return self.enabled and (self.enable_photometric_dr or self.enable_depth_dr)

    @property
    def needs_halo_tile(self) -> bool:
        if not self.has_sensor_post_dr:
            return False
        need_blur = self.enable_photometric_dr and max(self.blur_range) > 0.0
        need_edge = self.enable_depth_dr and self.depth_edge_dropout_prob > 0.0
        return bool(need_blur or need_edge)

    @classmethod
    def tabletop_manipulation_preset(
        cls,
        seed: int = 42,
        full_color_link_names: tuple[str, ...] = (
            "cube",
            "box",
            "object",
            "target",
            "obstacle",
            "distractor",
        ),
        include_depth_dr: bool = True,
    ) -> "VisualDRCfg":
        """Turnkey preset for scratch-CNN / VLA pixel-e2e tabletop manipulation Sim-to-Real."""
        return cls(
            enabled=True,
            seed=seed,
            extrinsics_pos_jitter_m=(0.015, 0.015, 0.015),
            extrinsics_rpy_jitter_deg=(1.5, 1.5, 1.5),
            fov_jitter_deg=2.5,
            principal_point_jitter_px=(2.0, 2.0),
            enable_link_material_dr=True,
            link_tint_range=(0.80, 1.20),
            full_color_link_names=full_color_link_names,
            link_roughness_jitter=0.18,
            key_light_dir_jitter_deg=18.0,
            key_light_exposure_range=(0.90, 1.12),
            enable_tabletop_dr=True,
            enable_photometric_dr=True,
            blur_range=(0.0, 0.35),
            enable_depth_dr=include_depth_dr,
        )

    @classmethod
    def navigation_rgbd_preset(
        cls,
        seed: int = 42,
        include_photometric_dr: bool = True,
        include_depth_dr: bool = True,
    ) -> "VisualDRCfg":
        """Turnkey preset for indoor/outdoor RGB-D navigation, UAV flight, and legged locomotion."""
        return cls(
            enabled=True,
            seed=seed,
            extrinsics_pos_jitter_m=(0.02, 0.02, 0.02),
            extrinsics_rpy_jitter_deg=(2.0, 2.0, 2.0),
            fov_jitter_deg=3.0,
            principal_point_jitter_px=(2.5, 2.5),
            enable_link_material_dr=True,
            link_tint_range=(0.82, 1.18),
            key_light_dir_jitter_deg=15.0,
            enable_tabletop_dr=False,
            enable_photometric_dr=include_photometric_dr,
            blur_range=(0.0, 0.30),
            enable_depth_dr=include_depth_dr,
        )


class VisualDRController:
    """Manages GPU-resident per-world & per-camera Domain Randomization tensors across episode resets."""

    def __init__(
        self,
        cfg: VisualDRCfg,
        num_cams: int,
        num_worlds: int,
        cams_per_world: int,
        num_links: int,
        link_names: Sequence[str],
        width: int,
        height: int,
        base_fov_deg: float,
        max_depth_m: float,
        device: torch.device,
        allow_cam_geom_dr: bool = True,
    ) -> None:
        if not allow_cam_geom_dr and (cfg.has_cam_extrinsics_dr or cfg.has_cam_intrinsics_dr):
            raise ValueError(
                "Mode A (GBufferSplitSpaceSensor) uses fixed-viewpoint pre-rendered 2D backgrounds; "
                "camera extrinsics/intrinsics jitter would misalign foreground links against the static "
                "background. Set extrinsics/FOV/principal-point jitter to 0 for Mode A, or use Mode B "
                "(SplitSpaceSensor 360-deg LightField capsule) for full geometric camera DR."
            )

        self.cfg = cfg
        self.num_cams = int(num_cams)
        self.num_worlds = int(num_worlds)
        self.cams_per_world = max(1, int(cams_per_world))
        self.num_links = max(1, int(num_links))
        self.W = int(width)
        self.H = int(height)
        self.base_fov_deg = float(base_fov_deg)
        self.default_max_depth_m = float(max_depth_m)
        self.dev = device

        self.active_seed: int = int(cfg.seed)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(self.active_seed)
        self.frame_idx: int = 0

        # Resolve which dynamic links use full RGB override vs multiplicative vertex-color tint
        override_set = {int(i) for i in cfg.full_color_link_indices if 0 <= int(i) < self.num_links}
        if cfg.full_color_link_names:
            lowered_keys = tuple(s.lower() for s in cfg.full_color_link_names)
            for idx, lname in enumerate(link_names):
                ln = lname.lower()
                if any(k in ln for k in lowered_keys):
                    override_set.add(idx)
        self._override_mask = torch.zeros((self.num_links,), dtype=torch.bool, device=self.dev)
        for idx in sorted(override_set):
            self._override_mask[idx] = True

        # 1. Camera extrinsics & intrinsics buffers
        self.ext_pos_delta_m = torch.zeros((self.num_cams, 3), dtype=torch.float32, device=self.dev)
        self.ext_quat_delta = torch.zeros((self.num_cams, 4), dtype=torch.float32, device=self.dev)
        self.ext_quat_delta[:, 0] = 1.0

        base_focal = 0.5 * float(self.W) / math.tan(0.5 * self.base_fov_deg * (math.pi / 180.0))
        self.cam_intrinsics = torch.empty((self.num_cams, 3), dtype=torch.float32, device=self.dev)
        self.cam_intrinsics[:, 0] = base_focal
        self.cam_intrinsics[:, 1] = 0.5 * float(self.W)
        self.cam_intrinsics[:, 2] = 0.5 * float(self.H)
        self.fov_deg_eff = torch.full(
            (self.num_cams,), self.base_fov_deg, dtype=torch.float32, device=self.dev
        )

        # 2. World-level 3D material, light & tabletop buffers (allocated only when enabled)
        self.link_mat_dr: torch.Tensor | None = None
        if cfg.enable_link_material_dr:
            self.link_mat_dr = torch.empty(
                (self.num_worlds, self.num_links, 4), dtype=torch.float32, device=self.dev
            )

        self.world_light_dr: torch.Tensor | None = None
        if cfg.has_key_light_dr:
            self.world_light_dr = torch.empty((self.num_worlds, 4), dtype=torch.float32, device=self.dev)

        self.world_table_dr: torch.Tensor | None = None
        if cfg.enable_tabletop_dr:
            self.world_table_dr = torch.empty((self.num_worlds, 8), dtype=torch.float32, device=self.dev)

        # 3. Sensor observation post-DR buffers
        self.photo_params: torch.Tensor | None = None
        if cfg.enable_photometric_dr:
            self.photo_params = torch.empty((self.num_cams, 12), dtype=torch.float32, device=self.dev)

        self.depth_params: torch.Tensor | None = None
        if cfg.enable_depth_dr:
            self.depth_params = torch.empty((self.num_cams, 8), dtype=torch.float32, device=self.dev)

        self.cam_base_seeds: torch.Tensor | None = None
        self.cam_frame_indices: torch.Tensor | None = None
        if cfg.has_sensor_post_dr:
            all_c = torch.arange(self.num_cams, dtype=torch.int64, device=self.dev)
            self.cam_base_seeds = _derive_cam_seeds(self.active_seed, all_c)
            self.cam_frame_indices = torch.zeros((self.num_cams,), dtype=torch.int32, device=self.dev)

        # Initial full-batch episode sample
        self.reset(env_ids=None, seed=self.active_seed)

    def _u(
        self, shape: tuple[int, ...], lo: float, hi: float, gen: torch.Generator | None = None
    ) -> torch.Tensor:
        if lo == hi:
            return torch.full(shape, float(lo), dtype=torch.float32, device=self.dev)
        g = self.gen if gen is None else gen
        return torch.empty(shape, dtype=torch.float32, device=self.dev).uniform_(
            float(lo), float(hi), generator=g
        )

    def _resolve_world_and_cam_ids(
        self,
        env_ids: torch.Tensor | Sequence[int] | None,
        cam_ids: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor | slice | None, torch.Tensor | slice, torch.Tensor | None, int, int, bool]:
        if env_ids is not None and cam_ids is not None:
            raise ValueError(
                "Pass either `env_ids` (world indices) or `cam_ids` (camera-stream indices), not both."
            )

        if env_ids is None and cam_ids is None:
            return slice(None), slice(None), None, self.num_worlds, self.num_cams, True

        if cam_ids is not None:
            if isinstance(cam_ids, torch.Tensor):
                c_t = cam_ids.to(device=self.dev, dtype=torch.long).reshape(-1)
            else:
                c_t = torch.tensor(list(cam_ids), dtype=torch.long, device=self.dev).reshape(-1)
            if c_t.numel() == 0:
                return None, c_t, c_t, 0, 0, False
            c_min, c_max = int(c_t.min().item()), int(c_t.max().item())
            if c_min < 0 or c_max >= self.num_cams:
                raise IndexError(f"`cam_ids` out of range [0, {self.num_cams}): got min={c_min}, max={c_max}")
            return None, c_t, c_t, 0, int(c_t.numel()), False

        assert env_ids is not None
        if isinstance(env_ids, torch.Tensor):
            w_t = env_ids.to(device=self.dev, dtype=torch.long).reshape(-1)
        else:
            w_t = torch.tensor(list(env_ids), dtype=torch.long, device=self.dev).reshape(-1)
        if w_t.numel() == 0:
            return w_t, w_t, w_t, 0, 0, False

        w_min, w_max = int(w_t.min().item()), int(w_t.max().item())
        if w_min < 0 or w_max >= self.num_worlds:
            raise IndexError(
                f"`env_ids` must be world indices in [0, {self.num_worlds}): got min={w_min}, max={w_max}. "
                f"To reset individual camera streams in [0, {self.num_cams}), pass `cam_ids=...`."
            )
        if self.cams_per_world == 1:
            c_t = w_t
        else:
            offsets = torch.arange(self.cams_per_world, dtype=torch.long, device=self.dev)
            c_t = (w_t.unsqueeze(1) * self.cams_per_world + offsets.unsqueeze(0)).reshape(-1)
        return w_t, c_t, c_t, int(w_t.numel()), int(c_t.numel()), False

    def reset(
        self,
        env_ids: torch.Tensor | Sequence[int] | None = None,
        seed: int | None = None,
        *,
        cam_ids: torch.Tensor | Sequence[int] | None = None,
    ) -> None:
        """Resamples episode-constant DR parameters for worlds `env_ids` or cameras `cam_ids`."""
        w_idx, c_idx, c_tensor, nw, nc, is_full = self._resolve_world_and_cam_ids(env_ids, cam_ids=cam_ids)
        if nw == 0 and nc == 0:
            return

        if is_full:
            if seed is not None:
                self.active_seed = int(seed)
                self.gen.manual_seed(self.active_seed)
            rng = self.gen
            self.frame_idx = 0
            if self.cam_base_seeds is not None and self.cam_frame_indices is not None:
                all_c = torch.arange(self.num_cams, dtype=torch.int64, device=self.dev)
                if seed is not None:
                    self.cam_base_seeds.copy_(_derive_cam_seeds(self.active_seed, all_c))
                else:
                    self.cam_base_seeds.copy_(
                        torch.randint(
                            1,
                            0x7FFFFFFFFFFFFFFF,
                            (self.num_cams,),
                            dtype=torch.int64,
                            generator=rng,
                            device=self.dev,
                        )
                    )
                self.cam_frame_indices.zero_()
        else:
            if seed is not None:
                rng = torch.Generator(device=self.dev)
                rng.manual_seed(int(seed))
            else:
                rng = self.gen
            if self.cam_base_seeds is not None and self.cam_frame_indices is not None:
                assert c_tensor is not None
                if seed is not None:
                    self.cam_base_seeds[c_idx] = _derive_cam_seeds(int(seed), c_tensor)
                else:
                    self.cam_base_seeds[c_idx] = torch.randint(
                        1, 0x7FFFFFFFFFFFFFFF, (nc,), dtype=torch.int64, generator=rng, device=self.dev
                    )
                self.cam_frame_indices[c_idx] = 0

        cfg = self.cfg

        # 1. Camera mounting extrinsics jitter
        if nc > 0 and cfg.has_cam_extrinsics_dr:
            px, py, pz = cfg.extrinsics_pos_jitter_m
            rr, rp, ry = cfg.extrinsics_rpy_jitter_deg
            dp = torch.stack(
                [
                    self._u((nc,), -abs(px), abs(px), rng),
                    self._u((nc,), -abs(py), abs(py), rng),
                    self._u((nc,), -abs(pz), abs(pz), rng),
                ],
                dim=-1,
            )
            drpy = torch.stack(
                [
                    self._u((nc,), -abs(rr), abs(rr), rng),
                    self._u((nc,), -abs(rp), abs(rp), rng),
                    self._u((nc,), -abs(ry), abs(ry), rng),
                ],
                dim=-1,
            )
            self.ext_pos_delta_m[c_idx] = dp
            self.ext_quat_delta[c_idx] = _rpy_deg_to_quat_wxyz(drpy)

        # 2. Camera pinhole intrinsics jitter
        if nc > 0 and cfg.has_cam_intrinsics_dr:
            df = abs(cfg.fov_jitter_deg)
            fov = self._u((nc,), self.base_fov_deg - df, self.base_fov_deg + df, rng).clamp(20.0, 145.0)
            focal = (0.5 * float(self.W)) / torch.tan(fov * (0.5 * math.pi / 180.0))
            jcx, jcy = cfg.principal_point_jitter_px
            cx = 0.5 * float(self.W) + self._u((nc,), -abs(jcx), abs(jcx), rng)
            cy = 0.5 * float(self.H) + self._u((nc,), -abs(jcy), abs(jcy), rng)
            self.fov_deg_eff[c_idx] = fov
            self.cam_intrinsics[c_idx] = torch.stack([focal, cx, cy], dim=-1)

        # 3. Per-world dynamic link albedo & roughness
        if nw > 0 and w_idx is not None and self.link_mat_dr is not None:
            t_lo, t_hi = cfg.link_tint_range
            c_lo, c_hi = cfg.full_color_rgb_range
            rj = abs(cfg.link_roughness_jitter)

            tint_rgb = self._u((nw, self.num_links, 3), t_lo, t_hi, rng)
            r_delta = self._u((nw, self.num_links, 1), -rj, rj, rng)
            # Negative w packs multiplicative tint mode: kernel extracts delta = (-w - 1.0)
            tint_w = -(1.0 + r_delta).clamp_min(0.05)
            mat = torch.cat([tint_rgb, tint_w], dim=-1)

            if bool(self._override_mask.any()):
                n_ovr = int(self._override_mask.sum().item())
                ovr_rgb = self._u((nw, n_ovr, 3), c_lo, c_hi, rng)
                ovr_rgh = self._u((nw, n_ovr, 1), max(0.05, 0.40 - rj), min(0.95, 0.40 + rj), rng)
                mat[:, self._override_mask, :] = torch.cat([ovr_rgb, ovr_rgh], dim=-1)
            self.link_mat_dr[w_idx] = mat

        # 4. Per-world key-light direction & dynamic exposure
        if nw > 0 and w_idx is not None and self.world_light_dr is not None:
            base_sun = torch.tensor([-0.48, -0.36, 0.80], dtype=torch.float32, device=self.dev)
            base_sun = base_sun / torch.linalg.norm(base_sun)
            ang_deg = abs(cfg.key_light_dir_jitter_deg)
            if ang_deg > 0.0:
                rpy = self._u((nw, 3), -ang_deg, ang_deg, rng)
                q_l = _rpy_deg_to_quat_wxyz(rpy)
                qv = q_l[:, 1:]
                qw = q_l[:, :1]
                v = base_sun.expand(nw, 3)
                tt = 2.0 * torch.linalg.cross(qv, v, dim=-1)
                sun_dir = F.normalize(v + qw * tt + torch.linalg.cross(qv, tt, dim=-1), dim=-1)
            else:
                sun_dir = base_sun.expand(nw, 3)
            elo, ehi = cfg.key_light_exposure_range
            exp_m = self._u((nw, 1), elo, ehi, rng)
            self.world_light_dr[w_idx] = torch.cat([sun_dir, exp_m], dim=-1)

        # 5. Per-world 3D procedural tabletop style & color palette
        if nw > 0 and w_idx is not None and self.world_table_dr is not None:
            styles = torch.tensor(cfg.tabletop_styles or (0,), dtype=torch.float32, device=self.dev)
            pick = torch.randint(0, len(styles), (nw, 1), generator=rng, device=self.dev)
            style_col = styles[pick]
            seeds_uv = self._u((nw, 2), -500.0, 500.0, rng)
            sc_mul = self._u((nw, 1), cfg.tabletop_scale_range[0], cfg.tabletop_scale_range[1], rng)
            tbl_rgb = self._u((nw, 3), cfg.tabletop_color_range[0], cfg.tabletop_color_range[1], rng)
            tbl_ctr = self._u((nw, 1), cfg.tabletop_contrast_range[0], cfg.tabletop_contrast_range[1], rng)
            self.world_table_dr[w_idx] = torch.cat([style_col, seeds_uv, sc_mul, tbl_rgb, tbl_ctr], dim=-1)

        # 6. Per-camera photometric curve parameters
        if nc > 0 and self.photo_params is not None:
            exp_g = self._u((nc, 1), cfg.exposure_gain_range[0], cfg.exposure_gain_range[1], rng)
            wb = abs(cfg.white_balance_jitter)
            wb_rgb = self._u((nc, 3), max(0.2, 1.0 - wb), 1.0 + wb, rng)
            gains = exp_g * wb_rgb
            bias = self._u((nc, 1), -abs(cfg.brightness_jitter), abs(cfg.brightness_jitter), rng)
            ctr = self._u((nc, 1), cfg.contrast_range[0], cfg.contrast_range[1], rng)
            gam = self._u((nc, 1), cfg.gamma_range[0], cfg.gamma_range[1], rng)
            sat = self._u((nc, 1), cfg.saturation_range[0], cfg.saturation_range[1], rng)
            hue_rad = self._u((nc, 1), -abs(cfg.hue_jitter_deg), abs(cfg.hue_jitter_deg), rng) * (
                math.pi / 180.0
            )
            blur = self._u((nc, 1), cfg.blur_range[0], cfg.blur_range[1], rng)
            vig = self._u((nc, 1), cfg.vignette_range[0], cfg.vignette_range[1], rng)
            shot = torch.full(
                (nc, 1), max(0.0, float(cfg.rgb_shot_noise_std)), dtype=torch.float32, device=self.dev
            )
            read = torch.full(
                (nc, 1), max(0.0, float(cfg.rgb_read_noise_std)), dtype=torch.float32, device=self.dev
            )
            self.photo_params[c_idx] = torch.cat(
                [gains, bias, ctr, gam, sat, hue_rad, blur, vig, shot, read], dim=-1
            )

        # 7. Per-camera parameterized depth noise & dropout parameters
        if nc > 0 and self.depth_params is not None:
            min_z = max(0.01, float(cfg.depth_min_m))
            max_z = min(float(cfg.depth_max_m), self.default_max_depth_m)
            max_base = max(0.0, float(cfg.depth_noise_base_m))
            max_quad = max(0.0, float(cfg.depth_noise_quad_m))
            base_thr = max(0.005, float(cfg.depth_edge_grad_thresh))
            max_eprob = min(max(float(cfg.depth_edge_dropout_prob), 0.0), 1.0)
            max_pprob = min(max(float(cfg.depth_patch_dropout_prob), 0.0), 0.95)
            max_qstep = max(0.0, float(cfg.depth_quant_step_m))

            if cfg.depth_randomize_strength:
                # Sample per-episode severity in [0, max] with 20% clean-depth episodes for zero clean/noisy gap
                clean_ep = self._u((nc, 1), 0.0, 1.0, rng) < 0.20
                d_min_col = torch.full((nc, 1), min_z, dtype=torch.float32, device=self.dev)
                d_max_col = torch.full((nc, 1), max_z, dtype=torch.float32, device=self.dev)
                b_col = torch.where(
                    clean_ep, torch.zeros_like(d_min_col), self._u((nc, 1), 0.0, max_base, rng)
                )
                q_col = torch.where(
                    clean_ep, torch.zeros_like(d_min_col), self._u((nc, 1), 0.0, max_quad, rng)
                )
                t_col = self._u((nc, 1), base_thr * 0.85, base_thr * 1.25, rng)
                ep_col = torch.where(
                    clean_ep, torch.zeros_like(d_min_col), self._u((nc, 1), 0.0, max_eprob, rng)
                )
                pp_raw = torch.where(
                    clean_ep, torch.zeros_like(d_min_col), self._u((nc, 1), 0.0, max_pprob, rng)
                )
                pz_col = torch.where(
                    pp_raw > 1e-5,
                    math.sqrt(2.0) * torch.erfinv((2.0 * pp_raw - 1.0).clamp(-0.99999, 0.99999)),
                    torch.full_like(pp_raw, -100.0),
                )
                qs_col = torch.where(
                    clean_ep, torch.zeros_like(d_min_col), self._u((nc, 1), 0.0, max_qstep, rng)
                )
                self.depth_params[c_idx] = torch.cat(
                    [d_min_col, d_max_col, b_col, q_col, t_col, ep_col, pz_col, qs_col], dim=-1
                )
            else:
                if max_pprob > 1e-6:
                    patch_z = float(math.sqrt(2.0) * torch.erfinv(torch.tensor(2.0 * max_pprob - 1.0)).item())
                else:
                    patch_z = -100.0
                row = torch.tensor(
                    [min_z, max_z, max_base, max_quad, base_thr, max_eprob, patch_z, max_qstep],
                    dtype=torch.float32,
                    device=self.dev,
                )
                self.depth_params[c_idx] = row.unsqueeze(0).expand(nc, 8)

    def build_intrinsic_matrices(self, n_cams: int | None = None) -> torch.Tensor:
        """Returns `[N, 3, 3]` pinhole intrinsic matrices `K` matching the active randomized cameras."""
        n = self.num_cams if n_cams is None else int(n_cams)
        intr = self.cam_intrinsics[:n]
        K = torch.zeros((n, 3, 3), dtype=torch.float32, device=self.dev)
        K[:, 0, 0] = intr[:, 0]
        K[:, 1, 1] = intr[:, 0]
        K[:, 0, 2] = intr[:, 1]
        K[:, 1, 2] = intr[:, 2]
        K[:, 2, 2] = 1.0
        return K
