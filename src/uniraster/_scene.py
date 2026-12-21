# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Cold-path conversion from UniSim visual scenes to SplitSpace meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from unisim.perception.batch_render import CameraSpec, RenderSceneDescription
from unisim.perception.descriptors import GeomType
from unisim.scene.entity_state import rotate_vector

from .sensors.geometry import DynamicMeshRegistry


@dataclass(frozen=True)
class ConvertedScene:
    static_vertices: np.ndarray
    static_triangles: np.ndarray
    static_triangle_colors: np.ndarray
    dynamic_meshes: DynamicMeshRegistry


def _lathe(profile: np.ndarray, segments: int) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[np.ndarray] = []
    rings: list[np.ndarray] = []
    for radius, height in profile:
        if abs(radius) < 1e-12:
            rings.append(np.array([len(vertices)], dtype=np.intp))
            vertices.append(np.array([0.0, 0.0, height], dtype=np.float32))
            continue
        angles = np.arange(segments, dtype=np.float64) * (2.0 * np.pi / segments)
        ring = np.stack(
            [radius * np.cos(angles), radius * np.sin(angles), np.full(segments, height)],
            axis=-1,
        )
        rings.append(np.arange(len(vertices), len(vertices) + segments, dtype=np.intp))
        vertices.extend(ring.astype(np.float32))

    triangles: list[list[int]] = []
    for lower, upper in zip(rings[:-1], rings[1:]):
        for index in range(segments):
            following = (index + 1) % segments
            if lower.size == 1:
                triangles.append([int(lower[0]), int(upper[following]), int(upper[index])])
            elif upper.size == 1:
                triangles.append([int(lower[index]), int(lower[following]), int(upper[0])])
            else:
                triangles.extend(
                    [
                        [int(lower[index]), int(lower[following]), int(upper[following])],
                        [int(lower[index]), int(upper[following]), int(upper[index])],
                    ]
                )
    return np.asarray(vertices, dtype=np.float32), np.asarray(triangles, dtype=np.int32)


def _box(size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = np.maximum(np.asarray(size, dtype=np.float64), 1e-9)
    vertices = np.array(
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
    triangles = np.array(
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
    return vertices, triangles


def _plane(extent: float) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [[-extent, -extent, 0.0], [extent, -extent, 0.0], [extent, extent, 0.0], [-extent, extent, 0.0]],
        dtype=np.float32,
    )
    return vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def primitive_mesh(
    geom_type: GeomType,
    size: np.ndarray,
    *,
    plane_extent: float,
    segments: int = 32,
    hemisphere_rings: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    if geom_type == GeomType.PLANE:
        return _plane(plane_extent)
    if geom_type == GeomType.BOX:
        return _box(size)
    if geom_type in (GeomType.SPHERE, GeomType.ELLIPSOID):
        radii = np.maximum(np.asarray(size, dtype=np.float64), 1e-9)
        if geom_type == GeomType.SPHERE:
            radii[:] = max(float(radii[0]), 1e-9)
        angles = np.linspace(-np.pi / 2.0, np.pi / 2.0, 2 * hemisphere_rings + 1)
        profile = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        vertices, triangles = _lathe(profile, segments)
        return vertices * radii.astype(np.float32), triangles
    if geom_type == GeomType.CYLINDER:
        radius, half_height = max(float(size[0]), 1e-9), max(float(size[1]), 1e-9)
        profile = np.array(
            [[0.0, -half_height], [radius, -half_height], [radius, half_height], [0.0, half_height]]
        )
        return _lathe(profile, segments)
    if geom_type == GeomType.CAPSULE:
        radius, half_height = max(float(size[0]), 1e-9), max(float(size[1]), 1e-9)
        lower = np.linspace(-np.pi / 2.0, 0.0, hemisphere_rings + 1)
        upper = np.linspace(0.0, np.pi / 2.0, hemisphere_rings + 1)[1:]
        profile = np.concatenate(
            [
                np.stack([radius * np.cos(lower), -half_height + radius * np.sin(lower)], axis=-1),
                np.stack([radius * np.cos(upper), half_height + radius * np.sin(upper)], axis=-1),
            ]
        )
        return _lathe(profile, segments)
    raise ValueError(f"unsupported primitive type {geom_type!r}")


def convert_scene(
    scene: RenderSceneDescription,
    cameras: tuple[CameraSpec, ...],
) -> ConvertedScene:
    max_far = max(camera.far for camera in cameras)
    plane_extent = max(10.0, 2.0 * max_far + float(np.linalg.norm(scene.geom_local_pos, axis=-1).max()))
    static_vertices: list[np.ndarray] = []
    static_triangles: list[np.ndarray] = []
    static_colors: list[np.ndarray] = []
    body_vertices: list[list[np.ndarray]] = [[] for _ in scene.body_names]
    body_triangles: list[list[np.ndarray]] = [[] for _ in scene.body_names]
    body_colors: list[list[np.ndarray]] = [[] for _ in scene.body_names]
    static_offset = 0
    body_offsets = [0] * scene.num_bodies

    for geom_index, geom_type in enumerate(scene.geom_types):
        if geom_type == GeomType.MESH:
            mesh_id = int(scene.geom_mesh_ids[geom_index])
            vertices = np.array(scene.meshes[mesh_id].points, dtype=np.float32, copy=True)
            triangles = np.array(scene.meshes[mesh_id].indices.reshape(-1, 3), dtype=np.int32, copy=True)
        else:
            vertices, triangles = primitive_mesh(
                geom_type, scene.geom_sizes[geom_index], plane_extent=plane_extent
            )
        vertices = (
            rotate_vector(scene.geom_local_quat[geom_index], vertices) + scene.geom_local_pos[geom_index]
        ).astype(np.float32)
        body_id = int(scene.geom_body_ids[geom_index])
        if body_id < 0:
            static_vertices.append(vertices)
            static_triangles.append(triangles + static_offset)
            static_colors.append(
                np.tile(scene.geom_colors[geom_index, :3], (len(triangles), 1)).astype(np.float32)
            )
            static_offset += len(vertices)
        else:
            body_vertices[body_id].append(vertices)
            body_triangles[body_id].append(triangles + body_offsets[body_id])
            body_colors[body_id].append(
                np.tile(scene.geom_colors[geom_index, :3], (len(vertices), 1)).astype(np.float32)
            )
            body_offsets[body_id] += len(vertices)

    registry = DynamicMeshRegistry()
    for body_index, body_name in enumerate(scene.body_names):
        if not body_vertices[body_index]:
            registry.add_box_link((0.001, 0.001, 0.001), name=body_name)
            continue
        registry.add_link_mesh(
            np.concatenate(body_vertices[body_index]),
            np.concatenate(body_triangles[body_index]),
            vertex_colors_rgb=np.concatenate(body_colors[body_index]),
            name=body_name,
        )

    if static_vertices:
        all_static_vertices = np.concatenate(static_vertices)
        all_static_triangles = np.concatenate(static_triangles)
        all_static_colors = np.concatenate(static_colors)
    else:
        all_static_vertices = np.empty((0, 3), dtype=np.float32)
        all_static_triangles = np.empty((0, 3), dtype=np.int32)
        all_static_colors = np.empty((0, 3), dtype=np.float32)
    return ConvertedScene(
        all_static_vertices,
        all_static_triangles,
        all_static_colors,
        registry,
    )
