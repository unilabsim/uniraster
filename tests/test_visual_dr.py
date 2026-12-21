# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""CPU controller and real Metal/CUDA rendering tests for visual domain randomization."""

from __future__ import annotations

import math
import platform
from pathlib import Path

import numpy as np
import pytest
import torch

import uniraster
from uniraster import DynamicMeshRegistry, SplitSpaceCameraCfg, VisualDRCfg
from uniraster.sensors.visual_dr import VisualDRController


def _controller(seed: int = 42, *, cams_per_world: int = 1) -> VisualDRController:
    cfg = VisualDRCfg.tabletop_manipulation_preset(seed=seed)
    return VisualDRController(
        cfg=cfg,
        num_cams=8,
        num_worlds=8 // cams_per_world,
        cams_per_world=cams_per_world,
        num_links=3,
        link_names=("table", "arm", "target_cube"),
        width=64,
        height=64,
        base_fov_deg=75.0,
        max_depth_m=25.0,
        device=torch.device("cpu"),
    )


def _registry() -> DynamicMeshRegistry:
    reg = DynamicMeshRegistry()
    reg.add_procedural_tabletop(size_xy_m=(1.10, 1.30), z_top_m=0.0)
    reg.add_cylinder_link(0.06, 0.36, color_rgb=(0.76, 0.78, 0.82), name="robot_arm_link")
    reg.add_box_link((0.14, 0.14, 0.14), color_rgb=(0.90, 0.22, 0.15), name="target_cube")
    return reg


def _make_capsule(path: Path) -> Path:
    uniraster.SceneCapsule(
        probes_pos_m=np.zeros((1, 3), dtype=np.float32),
        probes_rgb_u8=np.tile(np.array([96, 128, 160], dtype=np.uint8), (1, 6, 8, 8, 1)),
        probes_rad_cm=np.full((1, 6, 8, 8), 500.0, dtype=np.float32),
    ).save(path)
    return path


def _available_backend(backend: str) -> bool:
    if backend == "metal":
        return platform.system() == "Darwin"
    return bool(torch.cuda.is_available())


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_visual_dr_render_and_clean_depth(tmp_path: Path, backend: str) -> None:
    if not _available_backend(backend):
        pytest.skip(f"{backend} is unavailable")
    capsule = _make_capsule(tmp_path / f"{backend}_dr.npz")
    n = 4
    dev = torch.device("cpu" if backend == "metal" else "cuda:0")
    dr = VisualDRCfg.tabletop_manipulation_preset(seed=77)
    dr.depth_randomize_strength = False
    dr.depth_patch_dropout_prob = 0.10
    dr.depth_edge_dropout_prob = 0.75
    cfg = SplitSpaceCameraCfg(capsule_path=capsule, width=64, height=64, fov_deg=75.0, visual_dr=dr)
    sensor = uniraster.SplitSpaceSensor(cfg, num_envs=n, device=backend, dynamic_meshes=_registry())

    pos = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    pos[:, 0] = -0.80
    pos[:, 2] = 0.45
    quat = torch.tensor([[0.98, 0.0, 0.198, 0.0]], device=dev).expand(n, 4).contiguous()
    links = torch.zeros((n, 3, 7), dtype=torch.float32, device=dev)
    links[:, :, 3] = 1.0
    links[:, 0, :3] = torch.tensor([0.35, 0.0, 0.0], device=dev)
    links[:, 1, :3] = torch.tensor([0.28, -0.12, 0.18], device=dev)
    links[:, 2, :3] = torch.tensor([0.36, 0.10, 0.07], device=dev)

    obs = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links).clone()
    clean = sensor.data.output["clean_rgbd"].clone()
    clean_depth = sensor.data.output["clean_depth"]
    assert obs.shape == (n, 64, 64, 4)
    assert not torch.equal(obs, clean)
    assert torch.isfinite(obs.float()).all()
    assert bool((clean_depth > 0.10).all())
    assert float((obs[..., 3] == 0).float().mean()) > 0.01
    assert sensor.data.intrinsic_matrices is not None
    assert sensor.data.intrinsic_matrices.shape == (n, 3, 3)
    assert sensor.data.fov_deg is not None
    assert float(sensor.data.fov_deg.std()) > 0.2

    # Full seeded reset replays both episode parameters and per-frame sensor noise exactly.
    sensor.reset(seed=77)
    first = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links).clone()
    second = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links).clone()
    sensor.reset(seed=77)
    replay = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links).clone()
    assert not torch.equal(first, second)
    assert torch.equal(first, replay)
    close = getattr(sensor, "close", None)
    if close is not None:
        close()


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_disabled_dr_is_bit_exact(tmp_path: Path, backend: str) -> None:
    if not _available_backend(backend):
        pytest.skip(f"{backend} is unavailable")
    capsule = _make_capsule(tmp_path / f"{backend}_off.npz")
    dev = torch.device("cpu" if backend == "metal" else "cuda:0")
    base_cfg = SplitSpaceCameraCfg(capsule, width=48, height=48, fov_deg=75.0)
    off_cfg = SplitSpaceCameraCfg(capsule, width=48, height=48, fov_deg=75.0, visual_dr=VisualDRCfg())
    base = uniraster.SplitSpaceSensor(base_cfg, 1, backend, _registry())
    off = uniraster.SplitSpaceSensor(off_cfg, 1, backend, _registry())
    cams = torch.zeros((1, 6), device=dev)
    poses = torch.zeros((1, 3, 7), device=dev)
    poses[..., 6] = 1.0
    poses[0, :, 0] = torch.tensor([35.0, 30.0, 38.0], device=dev)
    poses[0, 1, 2] = 18.0
    poses[0, 2, 2] = 9.0
    expected = base.render_raw_cuda(cams, poses).clone()
    actual = off.render_raw_cuda(cams, poses).clone()
    assert torch.equal(actual, expected)
    assert off.out_obs_rgbd_f16 is None
    assert base.data.fov_deg is None
    for instance in (base, off):
        close = getattr(instance, "close", None)
        if close is not None:
            close()


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_individual_kernel_dr_factors(tmp_path: Path, backend: str) -> None:
    """Optional DR tables must stay null when only one kernel factor is enabled."""
    if not _available_backend(backend):
        pytest.skip(f"{backend} is unavailable")
    capsule = _make_capsule(tmp_path / f"{backend}_factors.npz")
    dev = torch.device("cpu" if backend == "metal" else "cuda:0")
    pos = torch.tensor([[-0.80, 0.0, 0.45]], device=dev)
    quat = torch.tensor([[math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0]], device=dev)
    links = torch.zeros((1, 3, 7), dtype=torch.float32, device=dev)
    links[..., 3] = 1.0
    links[0, :, :3] = torch.tensor([[0.35, 0.0, 0.0], [0.28, -0.12, 0.18], [0.36, 0.10, 0.07]], device=dev)

    def render(dr: VisualDRCfg | None) -> torch.Tensor:
        cfg = SplitSpaceCameraCfg(capsule, width=48, height=48, visual_dr=dr)
        sensor = uniraster.SplitSpaceSensor(cfg, 1, backend, _registry())
        result = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links).clone()
        close = getattr(sensor, "close", None)
        if close is not None:
            close()
        return result

    baseline = render(None)
    factors = [
        VisualDRCfg(enabled=True, seed=9, enable_link_material_dr=True, full_color_link_names=("cube",)),
        VisualDRCfg(enabled=True, seed=9, key_light_dir_jitter_deg=20.0, key_light_exposure_range=(0.7, 1.3)),
        VisualDRCfg(enabled=True, seed=9, enable_tabletop_dr=True),
        VisualDRCfg(enabled=True, seed=9, fov_jitter_deg=5.0, principal_point_jitter_px=(3.0, 3.0)),
    ]
    for index, cfg in enumerate(factors):
        actual = render(cfg)
        assert not torch.equal(actual, baseline), f"factor {index} did not change the native render"
        assert torch.isfinite(actual.float()).all()
        if index < 3:
            assert torch.equal(actual[..., 3], baseline[..., 3]), f"factor {index} corrupted camera geometry"


def test_controller_reset_isolation_determinism_and_multicam() -> None:
    dr = _controller(cams_per_world=2)
    mat0 = dr.link_mat_dr.clone()
    table0 = dr.world_table_dr.clone()
    intr0 = dr.cam_intrinsics.clone()
    dr.reset(env_ids=[1, 3])
    assert torch.equal(dr.link_mat_dr[0], mat0[0])
    assert torch.equal(dr.link_mat_dr[2], mat0[2])
    assert not torch.equal(dr.link_mat_dr[1], mat0[1])
    assert not torch.equal(dr.world_table_dr[3], table0[3])
    assert torch.equal(dr.cam_intrinsics[:2], intr0[:2])
    assert torch.equal(dr.cam_intrinsics[4:6], intr0[4:6])
    assert not torch.equal(dr.cam_intrinsics[2:4], intr0[2:4])

    dr.reset(seed=999)
    snap = dr.link_mat_dr.clone()
    dr.reset(env_ids=[0, 1, 2])
    dr.reset(seed=999)
    assert torch.equal(dr.link_mat_dr, snap)

    before = dr.link_mat_dr.clone()
    intr_before = dr.cam_intrinsics.clone()
    dr.reset(cam_ids=[1, 5], seed=777)
    assert torch.equal(dr.link_mat_dr, before)
    assert not torch.equal(dr.cam_intrinsics[1], intr_before[1])
    assert not torch.equal(dr.cam_intrinsics[5], intr_before[5])
    for cid in (0, 2, 3, 4, 6, 7):
        assert torch.equal(dr.cam_intrinsics[cid], intr_before[cid])
    with pytest.raises(IndexError):
        dr.reset([4])
    with pytest.raises(IndexError):
        dr.reset(cam_ids=[8])
    with pytest.raises(ValueError):
        dr.reset([1], cam_ids=[1])


def test_gbuffer_rejects_camera_geometry_dr() -> None:
    reg = _registry()
    with pytest.raises(ValueError, match="fixed-viewpoint"):
        VisualDRController(
            cfg=VisualDRCfg(enabled=True, fov_jitter_deg=4.0),
            num_cams=2,
            num_worlds=2,
            cams_per_world=1,
            num_links=reg.num_links,
            link_names=reg.link_names,
            width=32,
            height=32,
            base_fov_deg=78.0,
            max_depth_m=25.0,
            device=torch.device("cpu"),
            allow_cam_geom_dr=False,
        )


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_gbuffer_material_and_sensor_dr(backend: str) -> None:
    if not _available_backend(backend):
        pytest.skip(f"{backend} is unavailable")
    dev = torch.device("cpu" if backend == "metal" else "cuda:0")
    reg = _registry()
    bg_rgb = np.full((1, 48, 48, 3), 140, dtype=np.uint8)
    bg_depth = np.full((1, 48, 48), 240.0, dtype=np.float32)
    dr = VisualDRCfg(
        enabled=True,
        seed=11,
        enable_link_material_dr=True,
        full_color_link_names=("cube",),
        enable_tabletop_dr=True,
        enable_photometric_dr=True,
        enable_depth_dr=True,
        depth_randomize_strength=False,
    )
    sensor = uniraster.GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, 2, device=backend, visual_dr=dr)
    poses = torch.zeros((2, 3, 7), dtype=torch.float32, device=dev)
    poses[..., 6] = 1.0
    poses[:, 0, 0] = 45.0
    poses[:, 2, 0] = 45.0
    poses[:, 2, 2] = 8.0
    cams = torch.tensor([[-40.0, 0.0, 40.0, -22.0, 0.0, 0.0]], device=dev).expand(2, 6).contiguous()
    obs = sensor.render(poses, cams).clone()
    clean = sensor.out_rgbd_np if backend == "metal" else sensor.out_rgbd_f16
    clean = torch.from_numpy(clean[:2]) if isinstance(clean, np.ndarray) else clean[:2]
    assert obs.shape == (2, 48, 48, 4)
    assert not torch.equal(obs, clean)
    assert torch.isfinite(obs.float()).all()
    close = getattr(sensor, "close", None)
    if close is not None:
        close()


def test_intrinsic_matrix_uses_square_pixels() -> None:
    dr = _controller()
    k = dr.build_intrinsic_matrices()
    assert k.shape == (8, 3, 3)
    assert torch.equal(k[:, 0, 0], k[:, 1, 1])
    expected_cx = torch.full((8,), 32.0)
    assert not torch.equal(dr.cam_intrinsics[:, 1], expected_cx)
    assert math.isclose(float(k[0, 2, 2]), 1.0)
