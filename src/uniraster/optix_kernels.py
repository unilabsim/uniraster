# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Warp and OptiX kernels for the backend-neutral batch renderer."""

from __future__ import annotations

import warp as wp
import warp_optix as wo

wp.set_module_options({"enable_backward": False})

GEOM_PLANE = 0
GEOM_SPHERE = 1
GEOM_BOX = 2
GEOM_CYLINDER = 3
GEOM_CAPSULE = 4
GEOM_ELLIPSOID = 5
GEOM_MESH = 6


@wp.struct
class RenderHit:
    distance: wp.float32
    normal: wp.vec3
    geom_id: wp.int32
    found: wp.int32


@wp.func
def quat_mul(a: wp.quat, b: wp.quat) -> wp.quat:
    return wp.quat(
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    )


@wp.func
def quat_rotate(q: wp.quat, v: wp.vec3) -> wp.vec3:
    return wp.quat_rotate(q, v)


@wp.func
def world_offset(world_id: int, grid: int, spacing: float) -> wp.vec3:
    center = 0.5 * float(grid - 1)
    cell = wp.vec3(float(world_id % grid), float((world_id // grid) % grid), float(world_id // (grid * grid)))
    return (cell - wp.vec3(center)) * spacing


@wp.func
def cell_range(origin: wp.vec3, direction: wp.vec3, extent: float, max_distance: float) -> wp.vec2:
    near = float(0.0)
    far = max_distance
    for axis in range(3):
        if direction[axis] != 0.0:
            a = (-extent - origin[axis]) / direction[axis]
            b = (extent - origin[axis]) / direction[axis]
            near = wp.max(near, wp.min(a, b))
            far = wp.min(far, wp.max(a, b))
        elif wp.abs(origin[axis]) > extent:
            far = -1.0
    return wp.vec2(near, far)


@wp.kernel
def compute_poses(
    body_pos: wp.array3d[float],
    body_quat: wp.array3d[float],
    env_origins: wp.array2d[float],
    geom_body_ids: wp.array[int],
    geom_local_pos: wp.array[wp.vec3],
    geom_local_quat: wp.array[wp.quat],
    camera_body_ids: wp.array[int],
    camera_local_pos: wp.array[wp.vec3],
    camera_local_quat: wp.array[wp.quat],
    num_geoms: int,
    geom_pos_out: wp.array2d[wp.vec3],
    geom_quat_out: wp.array2d[wp.quat],
    camera_pos_out: wp.array2d[wp.vec3],
    camera_quat_out: wp.array2d[wp.quat],
):
    world_id, item = wp.tid()
    if item < num_geoms:
        body_id = geom_body_ids[item]
        local_pos = geom_local_pos[item]
        local_quat = geom_local_quat[item]
        if body_id >= 0:
            parent_pos = wp.vec3(
                body_pos[world_id, body_id, 0] - env_origins[world_id, 0],
                body_pos[world_id, body_id, 1] - env_origins[world_id, 1],
                body_pos[world_id, body_id, 2] - env_origins[world_id, 2],
            )
            parent_quat = wp.quat(
                body_quat[world_id, body_id, 1],
                body_quat[world_id, body_id, 2],
                body_quat[world_id, body_id, 3],
                body_quat[world_id, body_id, 0],
            )
            geom_pos_out[world_id, item] = parent_pos + quat_rotate(parent_quat, local_pos)
            geom_quat_out[world_id, item] = quat_mul(parent_quat, local_quat)
        else:
            geom_pos_out[world_id, item] = local_pos
            geom_quat_out[world_id, item] = local_quat
    else:
        camera_id = item - num_geoms
        body_id = camera_body_ids[camera_id]
        local_pos = camera_local_pos[camera_id]
        local_quat = camera_local_quat[camera_id]
        if body_id >= 0:
            parent_pos = wp.vec3(
                body_pos[world_id, body_id, 0] - env_origins[world_id, 0],
                body_pos[world_id, body_id, 1] - env_origins[world_id, 1],
                body_pos[world_id, body_id, 2] - env_origins[world_id, 2],
            )
            parent_quat = wp.quat(
                body_quat[world_id, body_id, 1],
                body_quat[world_id, body_id, 2],
                body_quat[world_id, body_id, 3],
                body_quat[world_id, body_id, 0],
            )
            camera_pos_out[world_id, camera_id] = parent_pos + quat_rotate(parent_quat, local_pos)
            camera_quat_out[world_id, camera_id] = quat_mul(parent_quat, local_quat)
        else:
            camera_pos_out[world_id, camera_id] = local_pos
            camera_quat_out[world_id, camera_id] = local_quat


@wp.func
def primitive_half_extents(kind: int, size: wp.vec3) -> wp.vec3:
    if kind == GEOM_SPHERE:
        return wp.vec3(size[0])
    if kind == GEOM_CAPSULE:
        return wp.vec3(size[0], size[0], size[0] + size[1])
    if kind == GEOM_CYLINDER:
        return wp.vec3(size[0], size[0], size[1])
    return size


@wp.kernel
def write_instances(
    geom_types: wp.array[int],
    geom_sizes: wp.array[wp.vec3],
    geom_radii: wp.array[float],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    instance_geom_ids: wp.array[int],
    mesh_accels: wp.array[wp.uint64],
    primitive_accel: wp.uint64,
    grid: int,
    spacing: float,
    extent: float,
    records: wp.array[wo.Instance],
):
    world_id, instance_id = wp.tid()
    geom_id = instance_geom_ids[instance_id]
    kind = geom_types[geom_id]
    linear = wp.quat_to_matrix(geom_quat[world_id, geom_id])
    accel = primitive_accel
    sbt_offset = wp.uint32(1)
    if kind == GEOM_MESH:
        accel = mesh_accels[geom_id]
        sbt_offset = wp.uint32(0)
    else:
        linear = linear @ wp.diag(primitive_half_extents(kind, geom_sizes[geom_id]))
    center = geom_pos[world_id, geom_id]
    translation = center + world_offset(world_id, grid, spacing)
    radius = geom_radii[geom_id]
    mask = wp.where(wp.max(wp.abs(center)) + radius > extent, wp.uint32(0), wp.uint32(0xFF))
    records[world_id * instance_geom_ids.shape[0] + instance_id] = wo.make_instance(
        linear,
        translation,
        accel,
        wp.uint32(geom_id),
        sbt_offset,
        mask,
        wp.uint32(wp.static(int(wo.InstanceFlags.DISABLE_ANYHIT))),
    )


@wp.func
def report_primitive_hit(distance: float, normal: wp.vec3, half: wp.vec3):
    if distance >= wp.optix_get_ray_tmin() and distance <= wp.optix_get_ray_tmax():
        object_normal = wp.normalize(wp.cw_div(wp.normalize(normal), half))
        wp.optix_report_intersection(
            distance,
            wp.uint32(0),
            wp.optix_float_as_uint32(object_normal[0]),
            wp.optix_float_as_uint32(object_normal[1]),
            wp.optix_float_as_uint32(object_normal[2]),
        )


@wp.func
def intersect_sphere(origin: wp.vec3, direction: wp.vec3, radius: float, half: wp.vec3):
    a = wp.dot(direction, direction)
    b = wp.dot(origin, direction)
    c = wp.dot(origin, origin) - radius * radius
    discriminant = b * b - a * c
    if a > 1.0e-12 and discriminant >= 0.0:
        root = wp.sqrt(discriminant)
        for index in range(2):
            distance = (-b + (2.0 * float(index) - 1.0) * root) / a
            report_primitive_hit(distance, origin + distance * direction, half)


@wp.func
def intersect_ellipsoid(origin: wp.vec3, direction: wp.vec3, radii: wp.vec3, half: wp.vec3):
    scaled_origin = wp.cw_div(origin, radii)
    scaled_direction = wp.cw_div(direction, radii)
    a = wp.dot(scaled_direction, scaled_direction)
    b = wp.dot(scaled_origin, scaled_direction)
    c = wp.dot(scaled_origin, scaled_origin) - 1.0
    discriminant = b * b - a * c
    if a > 1.0e-12 and discriminant >= 0.0:
        root = wp.sqrt(discriminant)
        radii_squared = wp.cw_mul(radii, radii)
        for index in range(2):
            distance = (-b + (2.0 * float(index) - 1.0) * root) / a
            point = origin + distance * direction
            report_primitive_hit(distance, wp.cw_div(point, radii_squared), half)


@wp.func
def intersect_box(origin: wp.vec3, direction: wp.vec3, size: wp.vec3, half: wp.vec3):
    near = float(-1.0e30)
    far = float(1.0e30)
    near_normal = wp.vec3(0.0)
    far_normal = wp.vec3(0.0)
    valid = bool(True)
    for axis in range(3):
        if wp.abs(direction[axis]) < 1.0e-12:
            if wp.abs(origin[axis]) > size[axis]:
                valid = False
        else:
            t0 = (-size[axis] - origin[axis]) / direction[axis]
            t1 = (size[axis] - origin[axis]) / direction[axis]
            n0 = wp.vec3(0.0)
            n1 = wp.vec3(0.0)
            n0[axis] = -1.0
            n1[axis] = 1.0
            if t0 > t1:
                temporary = t0
                t0 = t1
                t1 = temporary
                temporary_normal = n0
                n0 = n1
                n1 = temporary_normal
            if t0 > near:
                near = t0
                near_normal = n0
            if t1 < far:
                far = t1
                far_normal = n1
            if near > far:
                valid = False
    if valid:
        report_primitive_hit(near, near_normal, half)
        report_primitive_hit(far, far_normal, half)


@wp.func
def intersect_cylinder(origin: wp.vec3, direction: wp.vec3, size: wp.vec3, half: wp.vec3):
    radius = size[0]
    half_height = size[1]
    a = direction[0] * direction[0] + direction[1] * direction[1]
    b = origin[0] * direction[0] + origin[1] * direction[1]
    c = origin[0] * origin[0] + origin[1] * origin[1] - radius * radius
    discriminant = b * b - a * c
    if a > 1.0e-12 and discriminant >= 0.0:
        root = wp.sqrt(discriminant)
        for index in range(2):
            distance = (-b + (2.0 * float(index) - 1.0) * root) / a
            point = origin + distance * direction
            if wp.abs(point[2]) <= half_height:
                report_primitive_hit(distance, wp.vec3(point[0], point[1], 0.0), half)
    if wp.abs(direction[2]) > 1.0e-12:
        for side in range(2):
            z = (2.0 * float(side) - 1.0) * half_height
            distance = (z - origin[2]) / direction[2]
            point = origin + distance * direction
            if point[0] * point[0] + point[1] * point[1] <= radius * radius:
                report_primitive_hit(distance, wp.vec3(0.0, 0.0, 2.0 * float(side) - 1.0), half)


@wp.func
def intersect_capsule(origin: wp.vec3, direction: wp.vec3, size: wp.vec3, half: wp.vec3):
    intersect_cylinder(origin, direction, size, half)
    for side in range(2):
        center = wp.vec3(0.0, 0.0, (2.0 * float(side) - 1.0) * size[1])
        shifted = origin - center
        a = wp.dot(direction, direction)
        b = wp.dot(shifted, direction)
        c = wp.dot(shifted, shifted) - size[0] * size[0]
        discriminant = b * b - a * c
        if a > 1.0e-12 and discriminant >= 0.0:
            root = wp.sqrt(discriminant)
            for index in range(2):
                distance = (-b + (2.0 * float(index) - 1.0) * root) / a
                point = origin + distance * direction
                if (2.0 * float(side) - 1.0) * point[2] >= size[1]:
                    report_primitive_hit(distance, point - center, half)


@wp.kernel(module="unique")
def primitive_intersection(geom_types: wp.array[int], geom_sizes: wp.array[wp.vec3]):
    geom_id = int(wp.optix_get_instance_id())
    kind = geom_types[geom_id]
    size = geom_sizes[geom_id]
    half = primitive_half_extents(kind, size)
    origin = wp.cw_mul(wp.optix_get_object_ray_origin(), half)
    direction = wp.cw_mul(wp.optix_get_object_ray_direction(), half)
    if kind == GEOM_SPHERE:
        intersect_sphere(origin, direction, size[0], half)
    elif kind == GEOM_ELLIPSOID:
        intersect_ellipsoid(origin, direction, size, half)
    elif kind == GEOM_BOX:
        intersect_box(origin, direction, size, half)
    elif kind == GEOM_CYLINDER:
        intersect_cylinder(origin, direction, size, half)
    elif kind == GEOM_CAPSULE:
        intersect_capsule(origin, direction, size, half)


@wp.func
def store_hit(normal: wp.vec3):
    hit = RenderHit()
    hit.distance = wp.optix_get_ray_tmax()
    hit.normal = normal
    hit.geom_id = int(wp.optix_get_instance_id())
    hit.found = 1
    wp.optix_store_payload(hit)


@wp.kernel(module="unique")
def triangle_closest_hit():
    vertices = wp.optix_get_triangle_vertex_data()
    object_normal = wp.normalize(wp.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]))
    store_hit(wp.optix_transform_normal_object_to_world(object_normal))


@wp.kernel(module="unique")
def primitive_closest_hit():
    object_normal = wp.vec3(
        wp.optix_uint32_as_float(wp.optix_get_attribute(0)),
        wp.optix_uint32_as_float(wp.optix_get_attribute(1)),
        wp.optix_uint32_as_float(wp.optix_get_attribute(2)),
    )
    store_hit(wp.optix_transform_normal_object_to_world(object_normal))


@wp.kernel(module="unique")
def render_miss():
    hit = RenderHit()
    hit.found = 0
    wp.optix_store_payload(hit)


@wp.func
def aces_tonemap(value: float) -> float:
    x = wp.max(value, 0.0)
    return float(wp.clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0))


@wp.func
def shade_surface(base: wp.vec3, normal: wp.vec3, view_direction: wp.vec3) -> wp.vec3:
    normal = wp.normalize(normal)
    if wp.dot(normal, view_direction) < 0.0:
        normal = -normal
    sun = wp.normalize(wp.vec3(-0.48, -0.36, 0.80))
    fill = wp.normalize(wp.vec3(0.42, 0.55, 0.72))
    diffuse_sun = 0.68 * wp.max(wp.dot(normal, sun), 0.0)
    diffuse_fill = 0.28 * wp.max(wp.dot(normal, fill), 0.0)
    hemisphere = 0.5 * normal[2] + 0.5
    ambient = wp.vec3(
        0.30 + 0.16 * hemisphere + 0.08 * (1.0 - hemisphere),
        0.31 + 0.16 * hemisphere + 0.06 * (1.0 - hemisphere),
        0.33 + 0.17 * hemisphere + 0.03 * (1.0 - hemisphere),
    )
    half_vector = wp.normalize(sun + view_direction)
    specular = 0.12 * wp.pow(wp.max(wp.dot(normal, half_vector), 0.0), 48.0)
    linear = wp.vec3(
        base[0] * (ambient[0] + diffuse_sun * 1.04 + diffuse_fill * 0.94) + specular,
        base[1] * (ambient[1] + diffuse_sun + diffuse_fill * 0.97) + specular,
        base[2] * (ambient[2] + diffuse_sun * 0.94 + diffuse_fill * 1.04) + specular,
    )
    return wp.vec3(aces_tonemap(linear[0]), aces_tonemap(linear[1]), aces_tonemap(linear[2]))


@wp.kernel(module="unique")
def render_raygen(
    scene: wp.uint64,
    geom_types: wp.array[int],
    geom_sizes: wp.array[wp.vec3],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    geom_colors: wp.array[wp.vec4],
    plane_geom_ids: wp.array[int],
    camera_pos: wp.array2d[wp.vec3],
    camera_quat: wp.array2d[wp.quat],
    camera_tan_half_fov: wp.array[float],
    camera_far: wp.array[float],
    num_cameras: int,
    grid: int,
    spacing: float,
    extent: float,
    rgbd_out: wp.array4d[wp.float16],
):
    view_id, py, px = wp.tid()
    world_id = view_id // num_cameras
    camera_id = view_id - world_id * num_cameras
    height = rgbd_out.shape[1]
    width = rgbd_out.shape[2]
    aspect = float(width) / float(height)
    tangent = camera_tan_half_fov[camera_id]
    local_direction = wp.normalize(
        wp.vec3(
            (2.0 * (float(px) + 0.5) / float(width) - 1.0) * aspect * tangent,
            (1.0 - 2.0 * (float(py) + 0.5) / float(height)) * tangent,
            -1.0,
        )
    )
    forward_cosine = -local_direction[2]
    far = camera_far[camera_id]
    max_distance = far / wp.max(forward_cosine, 1.0e-6)
    origin = camera_pos[world_id, camera_id]
    direction = quat_rotate(camera_quat[world_id, camera_id], local_direction)
    best_distance = float(max_distance)
    best_geom_id = int(-1)
    best_normal = wp.vec3(0.0)

    for plane_index in range(plane_geom_ids.shape[0]):
        geom_id = plane_geom_ids[plane_index]
        normal = quat_rotate(geom_quat[world_id, geom_id], wp.vec3(0.0, 0.0, 1.0))
        denominator = wp.dot(direction, normal)
        if denominator < -1.0e-8:
            distance = wp.dot(geom_pos[world_id, geom_id] - origin, normal) / denominator
            if distance >= 0.0 and distance < best_distance:
                best_distance = distance
                best_geom_id = geom_id
                best_normal = normal

    interval = cell_range(origin, direction, extent, best_distance)
    if scene != wp.uint64(0) and interval[1] >= interval[0]:
        hit = RenderHit()
        hit.found = 0
        wp.optix_trace(
            scene,
            origin + world_offset(world_id, grid, spacing),
            direction,
            best_distance,
            hit,
            interval[0],
        )
        if hit.found != 0 and hit.distance < best_distance:
            best_distance = hit.distance
            best_geom_id = hit.geom_id
            best_normal = hit.normal

    color = wp.vec3(0.0)
    depth = far
    if best_geom_id >= 0:
        base_color = geom_colors[best_geom_id]
        color = shade_surface(wp.vec3(base_color[0], base_color[1], base_color[2]), best_normal, -direction)
        depth = wp.min(best_distance * forward_cosine, far)
    rgbd_out[view_id, py, px, 0] = wp.float16(color[0])
    rgbd_out[view_id, py, px, 1] = wp.float16(color[1])
    rgbd_out[view_id, py, px, 2] = wp.float16(color[2])
    rgbd_out[view_id, py, px, 3] = wp.float16(depth)


__all__ = [
    "GEOM_BOX",
    "GEOM_CAPSULE",
    "GEOM_CYLINDER",
    "GEOM_ELLIPSOID",
    "GEOM_MESH",
    "GEOM_PLANE",
    "GEOM_SPHERE",
    "compute_poses",
    "primitive_closest_hit",
    "primitive_intersection",
    "render_miss",
    "render_raygen",
    "triangle_closest_hit",
    "write_instances",
]
