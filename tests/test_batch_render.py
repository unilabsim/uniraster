# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""UniSim scene conversion and SplitSpace batch-renderer coverage."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import unisim
from unisim.perception.batch_render import CameraSpec, RenderSceneDescription
from unisim.perception.descriptors import GeomType, MeshDescription
from unisim.utils.math import np_quat_apply, np_quat_mul

import uniraster
from uniraster._scene import convert_scene, primitive_mesh
from uniraster.batch_render import SplitSpaceBatchRenderer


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


def _mesh_scene(points: np.ndarray, indices: np.ndarray) -> RenderSceneDescription:
    return RenderSceneDescription(
        body_names=("mesh",),
        geom_types=(GeomType.MESH,),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0], dtype=np.intp),
        geom_colors=np.array([[0.4, 0.5, 0.6, 1.0]], dtype=np.float32),
        meshes=(MeshDescription("grid", points, indices),),
        geom_mesh_ids=np.array([0], dtype=np.intp),
    )


def test_public_entry_point_and_capabilities() -> None:
    renderer = uniraster.create_batch_renderer(num_envs=3, num_cameras=2, width=16, height=12)
    assert isinstance(renderer, SplitSpaceBatchRenderer)
    assert renderer.renderer_type == "uniraster"
    assert renderer.output_spec.shape == (3, 2, 12, 16, 4)
    capabilities = renderer.get_render_capabilities()
    assert capabilities.supports_tensor_pose_sync
    assert capabilities.supports_tensor_render
    assert capabilities.supports_meshes
    assert not capabilities.supports_transparency
    assert not capabilities.supports_camera_filter
    assert not capabilities.supports_cuda_graph
    renderer.close()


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_triangle_soup_render_matches_shared_vertex_mesh() -> None:
    points = np.array([(x, y, 0.0) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)], dtype=np.float32)
    triangles = np.array(
        [
            [0, 3, 4],
            [0, 4, 1],
            [1, 4, 5],
            [1, 5, 2],
            [3, 6, 7],
            [3, 7, 4],
            [4, 7, 8],
            [4, 8, 5],
        ],
        dtype=np.int32,
    )
    flat_indices = triangles.reshape(-1)
    scenes = (
        _mesh_scene(points, flat_indices),
        _mesh_scene(points[flat_indices], np.arange(flat_indices.size, dtype=np.int32)),
    )
    frames = []
    for scene in scenes:
        renderer = uniraster.create_batch_renderer(
            num_envs=1, num_cameras=1, width=32, height=32, face_res=16
        )
        renderer.materialize(scene)
        renderer.bind_pose_layout(scene.body_names)
        renderer.bind_cameras((_camera(width=32, height=32),))
        assert (renderer._sensor.V, renderer._sensor.T) in ((9, 8), (24, 8))
        pos = torch.zeros((1, 1, 3), dtype=torch.float32, device="cuda")
        quat = torch.zeros((1, 1, 4), dtype=torch.float32, device="cuda")
        quat[..., 0] = 1.0
        renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pos, quat))
        frames.append(renderer.render_tensor().rgbd.clone())
        pos[..., 0] = 1.5
        frames.append(renderer.render_tensor().rgbd.clone())
        renderer.close()
    torch.testing.assert_close(frames[2], frames[0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(frames[3], frames[1], atol=0.0, rtol=0.0)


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
    areas = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=-1)
    assert np.isfinite(vertices).all()
    assert np.all(areas > 0.0)


def test_unisim_factory_dispatches_the_plugin(monkeypatch) -> None:
    monkeypatch.setattr(
        unisim.perception.batch_render,
        "BATCH_RENDERER_SPECS",
        (unisim.PluginSpec("uniraster", "uniraster", "available"),),
    )
    renderer = unisim.create_batch_renderer("uniraster", num_envs=2, num_cameras=1, width=8, height=8)
    assert isinstance(renderer, SplitSpaceBatchRenderer)
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_multi_camera_opengl_and_tensor_output() -> None:
    renderer = uniraster.create_batch_renderer(num_envs=2, num_cameras=2, width=16, height=16, face_res=64)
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
    renderer = uniraster.create_batch_renderer(num_envs=2, num_cameras=1, width=16, height=16, face_res=64)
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
    renderer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_invalid_tensor_env_ids_are_deferred_without_readback(monkeypatch) -> None:
    renderer = uniraster.create_batch_renderer(num_envs=2, num_cameras=1, width=16, height=16, face_res=64)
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


def _rotation(axis: tuple[float, float, float], degrees: float) -> np.ndarray:
    """Unit wxyz quaternion of a rotation about ``axis``."""
    unit = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    half = np.deg2rad(degrees) / 2.0
    return np.concatenate([[np.cos(half)], np.sin(half) * unit])


def _opengl_axes(camera_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward (-Z), right (+X), and up (+Y) of one OpenGL camera frame."""
    return (
        np_quat_apply(camera_quat, [0.0, 0.0, -1.0]),
        np_quat_apply(camera_quat, [1.0, 0.0, 0.0]),
        np_quat_apply(camera_quat, [0.0, 1.0, 0.0]),
    )


def _pixel(relative: np.ndarray, axes: tuple[np.ndarray, ...], size: int) -> np.ndarray:
    """Pixel-centre ``(row, col)`` of a point given relative to the camera.

    The contract samples pixels at their centres row-major from the top-left
    with square pixels, the principal point at the image center, and here a
    vertical field of view of 45 degrees.
    """
    forward, right, up = axes
    focal = 0.5 * size / np.tan(np.deg2rad(45.0) / 2.0)
    depth = relative @ forward
    return np.array(
        [0.5 * size - focal * (relative @ up) / depth, 0.5 * size + focal * (relative @ right) / depth]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_image_follows_the_opengl_camera_frame_for_every_orientation() -> None:
    """A flat red tile on a gray floor must land where the bound camera puts it.

    The symmetric conformance slab cannot see an image rotation, and a camera
    that looks exactly up or down is the pole of the yaw/roll decomposition.
    Every camera is placed so the tile lies off-center with its long edge
    along world ``+X``; the tile is flat so its side faces cannot bias it.
    """
    size = 128
    half_extents = (0.06, 0.025, 0.002)
    top = np.array([0.0, 0.0, 2.0 * half_extents[2]])
    orientations = {
        f"vertical-roll-{roll:g}": _rotation((0.0, 0.0, 1.0), roll)
        for roll in (0.0, 45.0, 90.0, 180.0, 200.0, 270.0)
    }
    orientations["vertical-tilt-0.002"] = _rotation((1.0, 0.0, 0.0), 0.002)
    orientations["vertical-tilt-0.05"] = _rotation((1.0, 0.0, 0.0), 0.05)
    orientations["pitch-down-80"] = _rotation((1.0, 0.0, 0.0), 10.0)
    orientations["pitch-down-30"] = _rotation((1.0, 0.0, 0.0), 60.0)
    orientations["yaw-120-pitch-down-70-roll-30"] = np_quat_mul(
        np_quat_mul(_rotation((0.0, 0.0, 1.0), 120.0), _rotation((1.0, 0.0, 0.0), 20.0)),
        _rotation((0.0, 0.0, 1.0), 30.0),
    )
    scene = RenderSceneDescription(
        body_names=("tile",),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array([[0.0, 0.0, 0.0], half_extents]),
        geom_local_pos=np.zeros((2, 3)),
        geom_local_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1)),
        geom_body_ids=np.array([-1, 0], dtype=np.intp),
        geom_colors=np.array([[0.2, 0.2, 0.2, 1.0], [1.0, 0.0, 0.0, 1.0]], dtype=np.float32),
    )
    # One metre in front of the tile, a quarter metre to its left and a quarter
    # metre above it, so the tile sits right of and below the image center.
    placements = {}
    for name, quat in orientations.items():
        forward, right, up = _opengl_axes(quat)
        placements[name] = (top - forward - 0.25 * right + 0.25 * up, quat)
    cameras = tuple(
        CameraSpec(
            name=name,
            width=size,
            height=size,
            fov_y=45.0,
            offset_pos=position,
            offset_quat=quat,
        )
        for name, (position, quat) in placements.items()
    )
    renderer = uniraster.create_batch_renderer(num_envs=1, num_cameras=len(cameras), width=size, height=size)
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras(cameras)
    pos = torch.zeros((1, 1, 3), dtype=torch.float32, device="cuda")
    quat = torch.zeros((1, 1, 4), dtype=torch.float32, device="cuda")
    quat[..., 0] = 1.0
    renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pos, quat))
    frames = renderer.render_tensor().rgbd[0].float().cpu().numpy()
    renderer.close()

    for index, (name, (position, camera_quat)) in enumerate(placements.items()):
        axes = _opengl_axes(camera_quat)
        center = _pixel(top - position, axes, size)
        along_x = _pixel(top + [0.05, 0.0, 0.0] - position, axes, size) - center
        frame = frames[index]
        red = (frame[..., 0] - frame[..., 1] > 0.15) & (frame[..., 0] - frame[..., 2] > 0.15)
        assert red.sum() >= 80, f"{name}: the tile is not fully in view ({red.sum()} pixels)"
        pixels = np.stack(np.nonzero(red), axis=1) + 0.5
        _, _, directions = np.linalg.svd(pixels - pixels.mean(axis=0), full_matrices=False)
        measured = np.degrees(np.arctan2(directions[0, 0], directions[0, 1]))
        expected = np.degrees(np.arctan2(along_x[0], along_x[1]))
        turned = (measured - expected + 90.0) % 180.0 - 90.0
        np.testing.assert_allclose(
            pixels.mean(axis=0), center, atol=1.0, err_msg=f"{name}: the tile is not where the camera puts it"
        )
        assert abs(turned) < 4.0, f"{name}: the image is turned by {turned:.1f} degrees"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "size, expected_near_pixels",
    [
        (8, 4),
        (16, 12),
        (32, 52),
        (64, 188),
        (128, 732),
    ],
)
@pytest.mark.parametrize("mounted_camera", [False, True])
def test_dynamic_sphere_poles_and_shared_edges_are_watertight(
    size: int, expected_near_pixels: int, mounted_camera: bool
) -> None:
    """Regression test for issue #13: shared edges near sphere poles must never leak backfaces or background."""
    if mounted_camera:
        scene = RenderSceneDescription(
            body_names=("cam_rig", "base"),
            geom_types=(GeomType.PLANE, GeomType.SPHERE),
            geom_sizes=np.array([[0.0, 0.0, 0.1], [0.1, 0.1, 0.1]], dtype=np.float64),
            geom_local_pos=np.zeros((2, 3), dtype=np.float64),
            geom_local_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (2, 1)),
            geom_body_ids=np.array([-1, 1], dtype=np.intp),
            geom_colors=np.array([[0.5, 0.5, 0.5, 1.0], [0.8, 0.3, 0.2, 1.0]], dtype=np.float32),
        )
        camera = _camera(
            name="top",
            width=size,
            height=size,
            fov_y=45.0,
            mount_body="cam_rig",
            offset_pos=[0.0, 0.0, 0.0],
        )
        pos = torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]]], dtype=torch.float32, device="cuda")
        quat = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda"
        )
    else:
        scene = RenderSceneDescription(
            body_names=("base",),
            geom_types=(GeomType.PLANE, GeomType.SPHERE),
            geom_sizes=np.array([[0.0, 0.0, 0.1], [0.1, 0.1, 0.1]], dtype=np.float64),
            geom_local_pos=np.zeros((2, 3), dtype=np.float64),
            geom_local_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (2, 1)),
            geom_body_ids=np.array([-1, 0], dtype=np.intp),
            geom_colors=np.array([[0.5, 0.5, 0.5, 1.0], [0.8, 0.3, 0.2, 1.0]], dtype=np.float32),
        )
        camera = _camera(name="top", width=size, height=size, fov_y=45.0, offset_pos=[0.0, 0.0, 2.0])
        pos = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32, device="cuda")
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device="cuda")

    renderer = uniraster.create_batch_renderer(
        num_envs=1, num_cameras=1, width=size, height=size, face_res=64
    )
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((camera,))
    renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pos, quat))
    origins = torch.zeros((1, 3), dtype=torch.float32, device="cuda")
    depth = renderer.render_tensor(origins, None).rgbd[0, 0, :, :, 3].float().cpu()
    renderer.close()

    sphere_front = (depth >= 0.90) & (depth <= 0.99)
    sphere_back = (depth >= 1.00) & (depth < 1.50)
    background = depth >= 1.95
    assert int(sphere_back.sum().item()) == 0, f"leaked back-facing sphere depth: {depth[sphere_back]}"
    assert int(sphere_front.sum().item()) == expected_near_pixels
    assert bool((sphere_front | background).all().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
@pytest.mark.parametrize("mount_z", [0.0, 0.1])
def test_mounted_camera_depth_and_dynamic_occlusion(mount_z: float) -> None:
    """A coincident or translated mount sees the floor when the box moves behind it."""
    scene = RenderSceneDescription(
        body_names=("mount", "box"),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array([[4.0, 4.0, 0.1], [0.3, 0.3, 0.2]]),
        geom_local_pos=np.zeros((2, 3)),
        geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        geom_body_ids=np.array([-1, 1], dtype=np.intp),
        geom_colors=np.array([[0.1, 0.1, 0.9, 1.0], [0.9, 0.1, 0.1, 1.0]], dtype=np.float32),
    )
    renderer = uniraster.create_batch_renderer(num_envs=2, width=32, height=32, face_res=64)
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((_camera(width=32, height=32, mount_body="mount", far=8.0),))
    pos = torch.zeros((2, 2, 3), device="cuda")
    pos[:, 0, 2] = mount_z
    pos[:, 1, 2] = torch.tensor([0.5, -0.5], device="cuda")
    quat = torch.zeros((2, 2, 4), device="cuda")
    quat[..., 0] = 1
    renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pos, quat))
    center = renderer.render_tensor().rgbd[:, 0, 16, 16].float()
    expected = torch.tensor([1.3, 2.0], device="cuda") + mount_z
    torch.testing.assert_close(center[:, 3], expected, atol=0.03, rtol=0)
    assert center[0, 0] > center[0, 2]
    assert center[1, 2] > center[1, 0]
    renderer.close()
