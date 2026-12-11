# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""UniSim scene conversion and SplitSpace batch-renderer coverage."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import unisim
from unisim.errors import UnsupportedCapabilityError
from unisim.perception.batch_render import CameraAxes, CameraSpec, RenderSceneDescription
from unisim.perception.descriptors import GeomType

import uniraster
from uniraster._scene import convert_scene, primitive_mesh
from uniraster.batch_render import SplitSpaceBatchRenderer
from uniraster.sensors.config import SplitSpaceCameraCfg


def _camera(**overrides) -> CameraSpec:
    values = {
        "name": "cam",
        "width": 8,
        "height": 8,
        "fov_y": 90.0,
        "offset_pos": [0.0, 0.0, 2.0],
        "offset_quat": [1.0, 0.0, 0.0, 0.0],
    }
    values.update(overrides)
    return CameraSpec(**values)


def _box_scene() -> RenderSceneDescription:
    return RenderSceneDescription(
        body_names=("box",),
        geom_types=(GeomType.BOX, GeomType.BOX),
        geom_sizes=np.array([[0.5, 0.25, 0.1], [0.2, 0.2, 0.2]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        geom_local_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1)),
        geom_body_ids=np.array([0, 0], dtype=np.intp),
        geom_colors=np.ones((2, 4), dtype=np.float32),
    )


def test_public_entry_point_and_capabilities() -> None:
    renderer = uniraster.create_batch_renderer(num_envs=3, num_cameras=2, width=16, height=12)
    assert isinstance(renderer, SplitSpaceBatchRenderer)
    assert renderer.renderer_type == "uniraster"
    assert renderer.output_spec.shape == (3, 2, 12, 16, 4)
    capabilities = renderer.get_render_capabilities()
    assert not capabilities.supports_host_readback
    assert not capabilities.supports_pose_sync
    assert capabilities.supports_tensor_pose_sync
    assert capabilities.supports_tensor_render
    assert capabilities.camera_axes == (CameraAxes.OPENGL,)
    assert capabilities.supports_meshes
    assert not capabilities.supports_transparency
    assert not capabilities.supports_camera_filter
    assert not capabilities.supports_cuda_graph
    with pytest.raises(ValueError, match="unknown camera axes"):
        _camera(axes="ros")
    renderer.close()


def test_standalone_camera_config_is_opengl_only() -> None:
    cfg = SplitSpaceCameraCfg(capsule_path="unused")
    assert cfg.convention == "opengl"
    with pytest.raises(ValueError, match="only the OpenGL convention"):
        SplitSpaceCameraCfg(capsule_path="unused", convention="ros")


def test_box_half_extents_and_multiple_geoms_share_one_body() -> None:
    converted = convert_scene(_box_scene(), (_camera(),))
    meshes = converted.dynamic_meshes.build_dict()
    positions = meshes["v_pos"] / 100.0
    positions[:, 1] *= -1.0
    assert meshes["num_links"] == 1
    assert len(positions) == 16
    np.testing.assert_allclose(positions[:8].min(axis=0), [-0.5, -0.25, -0.1])
    np.testing.assert_allclose(positions[:8].max(axis=0), [0.5, 0.25, 0.1])
    np.testing.assert_allclose(positions[8:].mean(axis=0), [1.0, 0.0, 0.0], atol=1e-8)


@pytest.mark.parametrize(
    "geom_type, size",
    [
        (GeomType.SPHERE, [0.5, 0.0, 0.0]),
        (GeomType.ELLIPSOID, [0.5, 0.4, 0.3]),
        (GeomType.CYLINDER, [0.5, 0.6, 0.0]),
        (GeomType.CAPSULE, [0.5, 0.6, 0.0]),
    ],
)
def test_primitive_meshes_have_positive_triangle_areas(geom_type, size) -> None:
    vertices, triangles = primitive_mesh(geom_type, np.asarray(size), plane_extent=10.0, segments=16)
    points = vertices[triangles]
    areas = 0.5 * np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=-1
    )
    assert np.isfinite(vertices).all()
    assert np.all(areas > 0.0)


def test_unisim_factory_dispatches_the_plugin(monkeypatch) -> None:
    monkeypatch.setattr(
        unisim.perception.batch_render,
        "BATCH_RENDERER_SPECS",
        (unisim.PluginSpec("uniraster", "uniraster", "available"),),
    )
    renderer = unisim.create_batch_renderer(
        "uniraster", num_envs=2, num_cameras=1, width=8, height=8
    )
    assert isinstance(renderer, SplitSpaceBatchRenderer)
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_multi_camera_opengl_and_tensor_output() -> None:
    renderer = uniraster.create_batch_renderer(
        num_envs=2, num_cameras=2, width=16, height=16, face_res=64
    )
    scene = _box_scene()
    renderer.materialize(scene)
    renderer.bind_cameras(
        (
            _camera(name="opengl", width=16, height=16),
            _camera(name="mounted", width=16, height=16, mount_body="box"),
        )
    )
    renderer.bind_pose_layout(scene.body_names)
    pos = torch.zeros((2, 1, 3), dtype=torch.float32, device="cuda")
    quat = torch.zeros((2, 1, 4), dtype=torch.float32, device="cuda")
    quat[..., 0] = 1.0
    renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pos, quat))
    result = renderer.render_tensor()
    assert result.rgbd.shape == (2, 2, 16, 16, 4)
    assert result.rgbd.dtype == torch.float16
    torch.testing.assert_close(
        result.depth[:, :, 7:9, 7:9, 0],
        torch.full((2, 2, 2, 2), 1.9, dtype=torch.float16, device="cuda"),
        atol=0.02,
        rtol=0.0,
    )
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tensor_hot_path_has_no_host_transfer_or_synchronization(monkeypatch) -> None:
    renderer = uniraster.create_batch_renderer(
        num_envs=2, num_cameras=1, width=16, height=16, face_res=64
    )
    scene = _box_scene()
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((_camera(width=16, height=16),))
    pos = torch.zeros((2, 1, 3), dtype=torch.float32, device="cuda")
    quat = torch.zeros((2, 1, 4), dtype=torch.float32, device="cuda")
    quat[..., 0] = 1.0
    pose = unisim.PoseTensorView(scene.body_names, pos, quat)
    origins = torch.zeros((2, 3), dtype=torch.float32, device="cuda")
    env_ids = torch.tensor([1], dtype=torch.int64, device="cuda")
    renderer.update_pose_tensor(pose)
    renderer.render_tensor(origins)
    renderer.render_tensor(origins, env_ids)
    torch.cuda.synchronize()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("host transfer or synchronization on the tensor hot path")

    for target in (torch, "as_tensor"), (torch, "tensor"), (torch.cuda, "synchronize"):
        monkeypatch.setattr(*target, forbidden)
    for name in ("cpu", "numpy", "to"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)

    for _ in range(3):
        renderer.update_pose_tensor(pose)
        renderer.render_tensor(origins)
        renderer.render_tensor(origins, env_ids)
    with pytest.raises(UnsupportedCapabilityError, match="device-only"):
        renderer.render()
    with pytest.raises(UnsupportedCapabilityError, match="supports_pose_sync"):
        renderer.update_pose(np.zeros((2, 1, 3)), np.tile([1.0, 0.0, 0.0, 0.0], (2, 1, 1)))
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_invalid_tensor_env_ids_are_deferred_without_readback(monkeypatch) -> None:
    renderer = uniraster.create_batch_renderer(
        num_envs=2, num_cameras=1, width=16, height=16, face_res=64
    )
    scene = _box_scene()
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((_camera(width=16, height=16),))
    pos = torch.zeros((2, 1, 3), dtype=torch.float32, device="cuda")
    quat = torch.zeros((2, 1, 4), dtype=torch.float32, device="cuda")
    quat[..., 0] = 1.0
    renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pos, quat))
    invalid_ids = torch.tensor([2, 2], dtype=torch.int64, device="cuda")

    def forbidden_cpu(*args: object, **kwargs: object) -> None:
        raise AssertionError("host readback during tensor environment-ID validation")

    monkeypatch.setattr(torch.Tensor, "cpu", forbidden_cpu)
    renderer.render_tensor(env_ids=invalid_ids)
    with pytest.raises(ValueError, match="duplicate or out-of-range"):
        renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_envs", [1, 2])
def test_unisim_batch_renderer_conformance(num_envs: int) -> None:
    renderer = uniraster.create_batch_renderer(
        num_envs=num_envs, num_cameras=1, width=32, height=32, face_res=64
    )
    unisim.assert_batch_renderer_conformance(renderer)
