# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""OptiX batch-renderer contract and native rendering coverage."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch
import unisim
from unisim.perception.batch_render import CameraSpec, RenderSceneDescription
from unisim.perception.descriptors import GeomType, MeshDescription, PoseTensorView

import uniraster
from uniraster.batch_render import SplitSpaceBatchRenderer

if torch.cuda.is_available():
    pytest.importorskip("warp_optix")


def _camera(**overrides) -> CameraSpec:
    values = {
        "name": "cam",
        "width": 32,
        "height": 32,
        "fov_y": 90.0,
        "offset_pos": [0.0, 0.0, 2.0],
        "offset_quat": [1.0, 0.0, 0.0, 0.0],
    }
    values.update(overrides)
    return CameraSpec(**values)


def _scene(geom_type: GeomType, size: list[float], color: list[float]) -> RenderSceneDescription:
    meshes = ()
    mesh_ids = None
    if geom_type == GeomType.MESH:
        meshes = (
            MeshDescription(
                "triangle",
                np.array([[-0.5, -0.5, 0.25], [0.5, -0.5, 0.25], [0.0, 0.5, 0.25]], dtype=np.float32),
                np.array([0, 1, 2], dtype=np.int32),
            ),
        )
        mesh_ids = np.array([0], dtype=np.intp)
    return RenderSceneDescription(
        body_names=("object",),
        geom_types=(geom_type,),
        geom_sizes=np.array([size]),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0], dtype=np.intp),
        geom_colors=np.array([color], dtype=np.float32),
        meshes=meshes,
        geom_mesh_ids=mesh_ids,
    )


def _identity_pose(scene: RenderSceneDescription, num_envs: int = 1) -> PoseTensorView:
    pos = torch.zeros((num_envs, scene.num_bodies, 3), dtype=torch.float32, device="cuda")
    quat = torch.zeros((num_envs, scene.num_bodies, 4), dtype=torch.float32, device="cuda")
    quat[..., 0] = 1.0
    return PoseTensorView(scene.body_names, pos, quat)


def _renderer(scene: RenderSceneDescription, **kwargs):
    renderer = uniraster.create_batch_renderer(
        backend="optix", num_envs=1, num_cameras=1, width=32, height=32, **kwargs
    )
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((_camera(width=renderer.width, height=renderer.height, fov_y=0.001),))
    return renderer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("num_envs", [1, 2])
def test_unisim_batch_renderer_conformance(num_envs: int) -> None:
    renderer = uniraster.create_batch_renderer(
        backend="optix", num_envs=num_envs, num_cameras=1, width=32, height=32
    )
    unisim.assert_batch_renderer_conformance(renderer)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "geom_type,size,color,expected_depth",
    [
        (GeomType.PLANE, [0.0, 0.0, 0.0], [0.1, 0.2, 0.9, 1.0], 2.0),
        (GeomType.SPHERE, [0.2, 0.0, 0.0], [0.9, 0.1, 0.1, 1.0], 1.8),
        (GeomType.BOX, [0.2, 0.2, 0.2], [0.1, 0.9, 0.1, 1.0], 1.8),
        (GeomType.CYLINDER, [0.2, 0.2, 0.0], [0.9, 0.1, 0.1, 1.0], 1.8),
        (GeomType.CAPSULE, [0.1, 0.2, 0.0], [0.1, 0.9, 0.1, 1.0], 1.7),
        (GeomType.ELLIPSOID, [0.2, 0.2, 0.3], [0.9, 0.1, 0.1, 1.0], 1.7),
        (GeomType.MESH, [0.0, 0.0, 0.0], [0.1, 0.1, 0.9, 1.0], 1.75),
    ],
)
def test_primitive_and_mesh_rgbd(geom_type, size, color, expected_depth: float) -> None:
    scene = _scene(geom_type, size, color)
    renderer = _renderer(scene)
    renderer.update_pose_tensor(_identity_pose(scene))
    frame = renderer.render_tensor().rgbd[0, 0, 16, 16].float()
    center_depth = renderer.render_tensor().depth[0, 0, 15:17, 15:17, 0].float().min()
    assert float(center_depth) == pytest.approx(expected_depth, abs=0.002)
    assert int(torch.argmax(frame[:3])) == int(np.argmax(color[:3]))
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_multi_camera_fov_mount_and_packed_pose() -> None:
    scene = _scene(GeomType.BOX, [0.2, 0.2, 0.2], [0.9, 0.1, 0.1, 1.0])
    renderer = uniraster.create_batch_renderer(
        backend="optix", num_envs=2, num_cameras=2, width=32, height=32
    )
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras(
        (
            _camera(name="wide", fov_y=90.0),
            _camera(name="mounted", fov_y=45.0, mount_body="object"),
        )
    )
    packed = torch.zeros((2, 1, 7), dtype=torch.float32, device="cuda")
    packed[..., 3] = 1.0
    pose = PoseTensorView(scene.body_names, packed[..., :3], packed[..., 3:])
    renderer.update_pose_tensor(pose)
    result = renderer.render_tensor().rgbd
    assert result.shape == (2, 2, 32, 32, 4)
    depth = result[..., 3:4]
    center = depth[:, :, 15:17, 15:17]
    torch.testing.assert_close(center, torch.full_like(center, 1.8), atol=0.002, rtol=0.0)
    packed[..., 0] = 0.5
    moved = renderer.render_tensor().rgbd
    torch.testing.assert_close(moved[:, 1, 15:17, 15:17, 3], center[:, 1, ..., 0], atol=0.002, rtol=0.0)
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tensor_hot_path_has_no_host_transfer_or_synchronization(monkeypatch) -> None:
    scene = _scene(GeomType.BOX, [0.2, 0.2, 0.2], [0.9, 0.1, 0.1, 1.0])
    renderer = _renderer(scene)
    pose = _identity_pose(scene, num_envs=1)
    origins = torch.zeros((1, 3), dtype=torch.float32, device="cuda")
    env_ids = torch.tensor([0], dtype=torch.int64, device="cuda")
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
    renderer.close()


def test_factory_preserves_default_and_rejects_unknown_backend() -> None:
    renderer = uniraster.create_batch_renderer()
    assert isinstance(renderer, SplitSpaceBatchRenderer)
    renderer.close()
    with pytest.raises(ValueError, match="unknown UniRaster backend"):
        uniraster.create_batch_renderer(backend="unknown")


def test_optix_module_is_lazy() -> None:
    code = (
        "import sys, uniraster; "
        "assert 'uniraster.optix_render' not in sys.modules; "
        "assert 'warp' not in sys.modules; "
        "assert 'warp_optix' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
