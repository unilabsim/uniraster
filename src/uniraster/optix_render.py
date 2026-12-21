# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""OptiX batch renderer consuming only UniSim's backend-neutral contract."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from unisim.errors import BackendError, OptionalDependencyError
from unisim.perception.batch_render import (
    BatchRenderer,
    CameraSpec,
    RendererCapabilities,
    RenderSceneDescription,
    RenderTensorResult,
)
from unisim.perception.descriptors import GeomType, PoseTensorView
from unisim.utils.math import np_quat_mul


@dataclass(frozen=True)
class _BoundCamera:
    spec: CameraSpec
    body_id: int
    offset_pos: np.ndarray
    offset_quat: np.ndarray


class OptixBatchRenderer(BatchRenderer):
    """Fixed-shape ray-traced RGB-D renderer with persistent Torch outputs."""

    renderer_type = "uniraster-optix"
    _num_envs: int
    _num_cameras: int
    _width: int
    _height: int
    _device: str
    _closed: bool
    _render_capabilities = RendererCapabilities(
        supports_dynamic_bodies=True,
        supports_primitives=True,
        supports_meshes=True,
        supports_plane=True,
        supports_transparency=False,
        supports_camera_filter=False,
        supports_rebuild=True,
        supports_tensor_pose_sync=True,
        supports_tensor_render=True,
        supports_device_output=True,
        torch_devices=("cuda",),
        stream_event_ownership="caller",
        supports_cuda_graph=False,
        camera_chunking="none",
    )

    def __init__(
        self,
        num_envs: int = 1,
        num_cameras: int = 1,
        width: int = 64,
        height: int = 64,
        *,
        device: str = "cuda:0",
    ) -> None:
        for name, value in (
            ("num_envs", num_envs),
            ("num_cameras", num_cameras),
            ("width", width),
            ("height", height),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if num_envs >= 1 << 24:
            raise ValueError("OptiX world cells require num_envs < 2**24")
        device = str(device)
        if device != "cuda" and not device.startswith("cuda:"):
            raise ValueError(f"uniraster OptiX requires a CUDA device, got {device!r}")
        if sys.version_info < (3, 12):
            raise OptionalDependencyError("uniraster OptiX requires Python 3.12 or newer")
        self._num_envs = num_envs
        self._num_cameras = num_cameras
        self._width = width
        self._height = height
        self._device = device
        self._scene: RenderSceneDescription | None = None
        self._cameras: tuple[_BoundCamera, ...] | None = None
        self._tensor_layout: tuple[str, ...] | None = None
        self._tensor_pos: Any = None
        self._tensor_quat: Any = None
        self._pose_pos_wp: Any = None
        self._pose_quat_wp: Any = None
        self._runtime: dict[str, Any] | None = None
        self._tensor_results: dict[int, RenderTensorResult] = {}
        self._tensor_selection_results: dict[int, RenderTensorResult] = {}
        self._closed = False
        self._torch_device: Any = None
        self._pose_pos: Any = None
        self._pose_quat: Any = None
        self._zero_origins: Any = None
        self._invalid_env_ids: Any = None

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def num_cameras(self) -> int:
        return self._num_cameras

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def materialize(self, scene: RenderSceneDescription) -> None:
        self._require_open()
        if self._scene is not None:
            raise BackendError("uniraster OptiX batch renderer is already materialized")
        self._install(scene)

    def bind_pose_layout(self, body_names: Sequence[str]) -> None:
        scene = self._require_materialized()
        if self._tensor_layout is not None:
            raise BackendError("uniraster OptiX tensor pose layout is already bound")
        names = tuple(body_names)
        if names != scene.body_names:
            raise ValueError(f"tensor body_names must equal {scene.body_names}, got {names}")
        self._tensor_layout = names

    def update_pose_tensor(self, pose: PoseTensorView) -> None:
        import torch

        scene = self._require_materialized()
        if self._tensor_layout is None:
            raise BackendError("uniraster OptiX requires bind_pose_layout before update_pose_tensor")
        if not isinstance(pose, PoseTensorView):
            raise TypeError("pose must be a PoseTensorView")
        if pose.body_names != scene.body_names:
            raise ValueError(f"tensor body order must equal {scene.body_names}")
        self._validate_pose_tensor(pose.pos_w, "pos_w", (self._num_envs, scene.num_bodies, 3), torch)
        self._validate_pose_tensor(pose.quat_w, "quat_w", (self._num_envs, scene.num_bodies, 4), torch)
        self._tensor_pos = pose.pos_w
        self._tensor_quat = pose.quat_w
        if self._runtime is not None:
            wp = self._runtime["wp"]
            self._pose_pos_wp = wp.from_torch(pose.pos_w)
            self._pose_quat_wp = wp.from_torch(pose.quat_w)

    def bind_cameras(self, cameras: Sequence[CameraSpec]) -> None:
        scene = self._require_materialized()
        specs = self._check_camera_binding(cameras)
        bound: list[_BoundCamera] = []
        for spec in specs:
            body_id = -1
            if spec.mount_body is not None:
                if spec.mount_body not in scene.body_names:
                    raise ValueError(f"camera {spec.name!r} mounts an unknown body {spec.mount_body!r}")
                body_id = scene.body_names.index(spec.mount_body)
            offset_pos = spec.offset_pos
            offset_quat = spec.offset_quat
            if spec.mount_site is not None:
                from unisim.scene.entity_state import rotate_vector

                offset_pos = spec.mount_site.pos + rotate_vector(spec.mount_site.quat, offset_pos)
                offset_quat = np_quat_mul(spec.mount_site.quat, offset_quat)
            bound.append(_BoundCamera(spec, body_id, offset_pos, offset_quat))
        if self._runtime is None:
            self._build_runtime(scene, tuple(bound))
        else:
            self._update_camera_runtime(tuple(bound))
        self._cameras = tuple(bound)

    def render_tensor(self, env_origins: Any | None = None, env_ids: Any | None = None) -> RenderTensorResult:
        import torch

        self._require_bound_cameras()
        if self._tensor_layout is None:
            raise BackendError("uniraster OptiX requires bind_pose_layout before render_tensor")
        origins = self._validate_tensor_origins(env_origins, torch)
        if env_ids is not None:
            if not isinstance(env_ids, torch.Tensor):
                raise TypeError("tensor env_ids must be a torch.Tensor")
            if env_ids.dtype != torch.int64 or env_ids.ndim != 1 or not env_ids.is_contiguous():
                raise TypeError("tensor env_ids must be a contiguous 1-D int64 tensor")
            if env_ids.device != self._torch_device:
                raise ValueError(f"tensor env_ids must live on {self._torch_device}")
        full = self._render_all(origins)
        if env_ids is None:
            result = self._tensor_results.get(self._num_envs)
            if result is None:
                result = RenderTensorResult(rgbd=full)
                self._tensor_results[self._num_envs] = result
            return result
        rows = int(env_ids.shape[0])
        safe_env_ids = env_ids
        if rows:
            sorted_ids = torch.sort(env_ids).values
            invalid = torch.any((env_ids < 0) | (env_ids >= self._num_envs))
            invalid = invalid | torch.any(sorted_ids[1:] == sorted_ids[:-1])
            assert self._invalid_env_ids is not None
            self._invalid_env_ids.logical_or_(invalid)
            safe_env_ids = env_ids.clamp(0, self._num_envs - 1)
        result = self._tensor_selection_results.get(rows)
        if result is None:
            result = RenderTensorResult(
                rgbd=torch.empty(
                    (rows, self._num_cameras, self._height, self._width, 4),
                    dtype=torch.float16,
                    device=self._torch_device,
                )
            )
            self._tensor_selection_results[rows] = result
        torch.index_select(full, 0, safe_env_ids, out=result.rgbd)
        return result

    def rebuild(self, scene: RenderSceneDescription) -> None:
        self._require_open()
        self._install(scene)

    def close(self) -> None:
        if self._closed:
            return
        invalid_env_ids = self._invalid_env_ids is not None and bool(self._invalid_env_ids.item())
        self._closed = True
        self._drop_runtime()
        self._scene = None
        self._cameras = None
        self._tensor_layout = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._pose_pos_wp = None
        self._pose_quat_wp = None
        self._pose_pos = None
        self._pose_quat = None
        self._zero_origins = None
        self._invalid_env_ids = None
        self._tensor_results.clear()
        self._tensor_selection_results.clear()
        if invalid_env_ids:
            raise ValueError("prior render_tensor detected duplicate or out-of-range environment IDs")

    def _install(self, scene: RenderSceneDescription) -> None:
        import torch

        scene = self._require_scene_support(scene)
        self._drop_runtime()
        self._scene = scene
        self._cameras = None
        self._tensor_layout = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._pose_pos_wp = None
        self._pose_quat_wp = None
        self._tensor_results.clear()
        self._tensor_selection_results.clear()
        self._torch_device = torch.device(self._device)
        if self._torch_device.index is None:
            self._torch_device = torch.device("cuda", torch.cuda.current_device())
        self._pose_pos = torch.zeros(
            (self._num_envs, scene.num_bodies, 3), dtype=torch.float32, device=self._torch_device
        )
        self._pose_quat = torch.zeros(
            (self._num_envs, scene.num_bodies, 4), dtype=torch.float32, device=self._torch_device
        )
        self._pose_quat[..., 0] = 1.0
        self._zero_origins = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._torch_device)
        self._invalid_env_ids = torch.zeros((), dtype=torch.bool, device=self._torch_device)

    def _build_runtime(self, scene: RenderSceneDescription, cameras: tuple[_BoundCamera, ...]) -> None:
        self._drop_runtime()
        try:
            import warp as wp
            import warp_optix as wo
        except ImportError as error:
            raise OptionalDependencyError(
                "uniraster OptiX requires the 'optix' extra: pip install 'uniraster[optix]'"
            ) from error
        from . import optix_kernels as kernels

        wp.init()
        device = str(self._torch_device)
        type_codes = {
            GeomType.PLANE: kernels.GEOM_PLANE,
            GeomType.SPHERE: kernels.GEOM_SPHERE,
            GeomType.BOX: kernels.GEOM_BOX,
            GeomType.CYLINDER: kernels.GEOM_CYLINDER,
            GeomType.CAPSULE: kernels.GEOM_CAPSULE,
            GeomType.ELLIPSOID: kernels.GEOM_ELLIPSOID,
            GeomType.MESH: kernels.GEOM_MESH,
        }
        geom_types = [type_codes[geom_type] for geom_type in scene.geom_types]
        instance_geom_ids = [index for index, kind in enumerate(scene.geom_types) if kind != GeomType.PLANE]
        plane_geom_ids = [index for index, kind in enumerate(scene.geom_types) if kind == GeomType.PLANE]
        local_quats = np.asarray(scene.geom_local_quat, dtype=np.float32)[..., [1, 2, 3, 0]]
        camera_quats = np.asarray([camera.offset_quat for camera in cameras], dtype=np.float32)[
            ..., [1, 2, 3, 0]
        ]
        max_far = max(camera.spec.far for camera in cameras)
        max_camera_distance = max(float(np.linalg.norm(camera.offset_pos)) for camera in cameras)
        scene_extent = 0.0
        geom_radii = np.zeros(scene.num_geoms, dtype=np.float32)
        for index, geom_type in enumerate(scene.geom_types):
            radius = 0.0
            if geom_type == GeomType.MESH:
                points = scene.meshes[int(scene.geom_mesh_ids[index])].points
                radius = float(np.linalg.norm(points, axis=-1).max())
            elif geom_type != GeomType.PLANE:
                radius = float(np.linalg.norm(scene.geom_sizes[index]))
            geom_radii[index] = radius
            scene_extent = max(scene_extent, float(np.linalg.norm(scene.geom_local_pos[index])) + radius)
        extent = max(1.0, 4.0 * scene_extent, max_far + max_camera_distance)
        spacing = 3.0 * extent
        grid = max(1, int(math.ceil(self._num_envs ** (1.0 / 3.0))))

        with wp.ScopedDevice(device):
            geometry: list[Any] = []
            mesh_accel_ids = np.zeros(scene.num_geoms, dtype=np.uint64)
            for mesh_index, mesh in enumerate(scene.meshes):
                points = wp.array(mesh.points, dtype=wp.vec3, device=device)
                indices = wp.array(mesh.indices, dtype=wp.int32, device=device)
                accel = wo.Accel([wo.triangles(points, indices, validate=False)], compact=True, device=device)
                geometry.extend((points, indices, accel))
                mesh_accel_ids[scene.geom_mesh_ids == mesh_index] = accel.id
            primitive_bounds = wp.array([[-1.001] * 3 + [1.001] * 3], dtype=wp.float32, device=device)
            primitive_accel = wo.Accel([wo.aabbs(bounds=primitive_bounds)], compact=True, device=device)
            geometry.extend((primitive_bounds, primitive_accel))

            arrays = {
                "geom_types": wp.array(geom_types, dtype=int, device=device),
                "geom_sizes": wp.array(scene.geom_sizes, dtype=wp.vec3, device=device),
                "geom_radii": wp.array(geom_radii, dtype=float, device=device),
                "geom_colors": wp.array(scene.geom_colors, dtype=wp.vec4, device=device),
                "geom_body_ids": wp.array(scene.geom_body_ids, dtype=int, device=device),
                "geom_local_pos": wp.array(scene.geom_local_pos, dtype=wp.vec3, device=device),
                "geom_local_quat": wp.array(local_quats, dtype=wp.quat, device=device),
                "geom_pos": wp.empty((self._num_envs, scene.num_geoms), dtype=wp.vec3, device=device),
                "geom_quat": wp.empty((self._num_envs, scene.num_geoms), dtype=wp.quat, device=device),
                "instance_geom_ids": wp.array(instance_geom_ids, dtype=int, device=device),
                "plane_geom_ids": wp.array(plane_geom_ids, dtype=int, device=device),
                "mesh_accels": wp.array(mesh_accel_ids, dtype=wp.uint64, device=device),
                "camera_body_ids": wp.array([camera.body_id for camera in cameras], dtype=int, device=device),
                "camera_local_pos": wp.array(
                    [camera.offset_pos for camera in cameras], dtype=wp.vec3, device=device
                ),
                "camera_local_quat": wp.array(camera_quats, dtype=wp.quat, device=device),
                "camera_pos": wp.empty((self._num_envs, self._num_cameras), dtype=wp.vec3, device=device),
                "camera_quat": wp.empty((self._num_envs, self._num_cameras), dtype=wp.quat, device=device),
                "camera_tan_half_fov": wp.array(
                    [math.tan(math.radians(camera.spec.fov_y) * 0.5) for camera in cameras],
                    dtype=float,
                    device=device,
                ),
                "camera_far": wp.array([camera.spec.far for camera in cameras], dtype=float, device=device),
            }
            records = wp.empty(self._num_envs * len(instance_geom_ids), dtype=wo.Instance, device=device)
            pipeline = wo.Pipeline(
                kernels.render_raygen,
                sbt=wo.SbtLayout(
                    miss=kernels.render_miss,
                    hit_groups={
                        "triangles": wo.HitGroup(closest_hit=kernels.triangle_closest_hit),
                        "primitives": wo.HitGroup(
                            closest_hit=kernels.primitive_closest_hit,
                            intersection=kernels.primitive_intersection,
                        ),
                    },
                ),
                payload_words=6,
                attribute_words=3,
                max_registers=72,
                graph_flags=wo.TraversableGraphFlags.ALLOW_SINGLE_LEVEL_INSTANCING,
                device=device,
            )
            import torch

            full_output = torch.empty(
                (self._num_envs * self._num_cameras, self._height, self._width, 4),
                dtype=torch.float16,
                device=self._torch_device,
            )
            runtime = {
                "wp": wp,
                "wo": wo,
                "kernels": kernels,
                "geometry": geometry,
                "primitive_accel": primitive_accel,
                "pipeline": pipeline,
                "records": records,
                "ias": None,
                "grid": grid,
                "spacing": spacing,
                "extent": extent,
                "scene_extent": scene_extent,
                "output_torch": full_output,
                "output_wp": wp.from_torch(full_output),
                **arrays,
            }
            self._runtime = runtime
            self._pose_pos_wp = wp.from_torch(self._pose_pos)
            self._pose_quat_wp = wp.from_torch(self._pose_quat)
            if self._tensor_pos is not None:
                self._pose_pos_wp = wp.from_torch(self._tensor_pos)
                self._pose_quat_wp = wp.from_torch(self._tensor_quat)
            self._update_acceleration(self._zero_origins, wp.get_stream(device))
            if instance_geom_ids:
                children = [item for item in geometry if isinstance(item, wo.Accel)]
                runtime["ias"] = wo.Accel(
                    [wo.instances(records, children)],
                    flags=wo.BuildFlags.ALLOW_UPDATE | wo.BuildFlags.PREFER_FAST_TRACE,
                    device=device,
                )

    def _update_camera_runtime(self, cameras: tuple[_BoundCamera, ...]) -> None:
        runtime = self._runtime
        if runtime is None:
            raise BackendError("uniraster OptiX runtime is not initialized")
        wp = runtime["wp"]
        device = str(self._torch_device)
        camera_quats = np.asarray([camera.offset_quat for camera in cameras], dtype=np.float32)[
            ..., [1, 2, 3, 0]
        ]
        with wp.ScopedDevice(device):
            runtime["camera_body_ids"] = wp.array(
                [camera.body_id for camera in cameras], dtype=int, device=device
            )
            runtime["camera_local_pos"] = wp.array(
                [camera.offset_pos for camera in cameras], dtype=wp.vec3, device=device
            )
            runtime["camera_local_quat"] = wp.array(camera_quats, dtype=wp.quat, device=device)
            runtime["camera_tan_half_fov"] = wp.array(
                [math.tan(math.radians(camera.spec.fov_y) * 0.5) for camera in cameras],
                dtype=float,
                device=device,
            )
            runtime["camera_far"] = wp.array(
                [camera.spec.far for camera in cameras], dtype=float, device=device
            )
        max_far = max(camera.spec.far for camera in cameras)
        max_camera_distance = max(float(np.linalg.norm(camera.offset_pos)) for camera in cameras)
        runtime["extent"] = max(1.0, 4.0 * runtime["scene_extent"], max_far + max_camera_distance)
        runtime["spacing"] = 3.0 * runtime["extent"]
        self._update_acceleration(self._zero_origins, wp.get_stream(device))

    def _update_acceleration(self, origins: Any, stream: Any) -> None:
        runtime = self._runtime
        if runtime is None:
            raise BackendError("uniraster OptiX runtime is not initialized")
        wp = runtime["wp"]
        kernels = runtime["kernels"]
        scene = self._require_materialized()
        wp.launch(
            kernels.compute_poses,
            dim=(self._num_envs, scene.num_geoms + self._num_cameras),
            inputs=[
                self._pose_pos_wp,
                self._pose_quat_wp,
                origins,
                runtime["geom_body_ids"],
                runtime["geom_local_pos"],
                runtime["geom_local_quat"],
                runtime["camera_body_ids"],
                runtime["camera_local_pos"],
                runtime["camera_local_quat"],
                scene.num_geoms,
            ],
            outputs=[
                runtime["geom_pos"],
                runtime["geom_quat"],
                runtime["camera_pos"],
                runtime["camera_quat"],
            ],
            stream=stream,
        )
        if runtime["records"].shape[0]:
            wp.launch(
                kernels.write_instances,
                dim=(self._num_envs, runtime["instance_geom_ids"].shape[0]),
                inputs=[
                    runtime["geom_types"],
                    runtime["geom_sizes"],
                    runtime["geom_radii"],
                    runtime["geom_pos"],
                    runtime["geom_quat"],
                    runtime["instance_geom_ids"],
                    runtime["mesh_accels"],
                    runtime["primitive_accel"].id,
                    runtime["grid"],
                    runtime["spacing"],
                    runtime["extent"],
                ],
                outputs=[runtime["records"]],
                stream=stream,
            )
            if runtime["ias"] is not None:
                runtime["ias"].refit(stream=stream)

    def _render_all(self, origins: Any) -> Any:
        import torch

        runtime = self._require_bound_cameras()
        wp = runtime["wp"]
        origins = self._zero_origins if origins is None else origins
        stream = wp.stream_from_torch(torch.cuda.current_stream(self._torch_device))
        self._update_acceleration(wp.from_torch(origins), stream)
        scene_id = runtime["ias"].id if runtime["ias"] is not None else 0
        runtime["wo"].launch(
            runtime["pipeline"],
            dim=(self._num_envs * self._num_cameras, self._height, self._width),
            inputs=[
                scene_id,
                runtime["geom_types"],
                runtime["geom_sizes"],
                runtime["geom_pos"],
                runtime["geom_quat"],
                runtime["geom_colors"],
                runtime["plane_geom_ids"],
                runtime["camera_pos"],
                runtime["camera_quat"],
                runtime["camera_tan_half_fov"],
                runtime["camera_far"],
                self._num_cameras,
                runtime["grid"],
                runtime["spacing"],
                runtime["extent"],
            ],
            outputs=[runtime["output_wp"]],
            stream=stream,
        )
        return runtime["output_torch"].view(self._num_envs, self._num_cameras, self._height, self._width, 4)

    def _drop_runtime(self) -> None:
        runtime = self._runtime
        if runtime is not None:
            for resource in (runtime["pipeline"], runtime["ias"], *runtime["geometry"]):
                if hasattr(resource, "close"):
                    resource.close()
        self._runtime = None
        self._pose_pos_wp = None
        self._pose_quat_wp = None

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("uniraster OptiX batch renderer is closed")

    def _require_materialized(self) -> RenderSceneDescription:
        self._require_open()
        if self._scene is None:
            raise BackendError("uniraster OptiX requires materialize before this operation")
        return self._scene

    def _require_bound_cameras(self) -> dict[str, Any]:
        self._require_materialized()
        if self._cameras is None or self._runtime is None:
            raise BackendError("uniraster OptiX requires bind_cameras before rendering")
        return self._runtime

    def _validate_pose_tensor(self, value: Any, name: str, shape: tuple[int, ...], torch: Any) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"tensor {name} must be a torch.Tensor")
        if value.dtype != torch.float32:
            raise TypeError(f"tensor {name} must have dtype float32")
        if tuple(value.shape) != shape:
            raise ValueError(f"tensor {name} must have shape {shape}, got {tuple(value.shape)}")
        if value.device != self._torch_device:
            raise ValueError(f"tensor {name} must live on {self._torch_device}")
        strides = tuple(int(stride) for stride in value.stride())
        if not strides or strides[-1] != 1 or any(stride <= 0 for stride in strides):
            raise ValueError(f"tensor {name} must have positive strides with innermost stride 1")
        intervals = sorted(
            (stride, stride * extent) for extent, stride in zip(value.shape, strides) if extent > 1
        )
        previous_start = -1
        previous_stop = 1
        for start, stop in intervals:
            if start == previous_start or start < previous_stop:
                raise ValueError(f"tensor {name} has overlapping strides {strides}")
            previous_start, previous_stop = start, stop

    def _validate_tensor_origins(self, origins: Any, torch: Any) -> Any:
        if origins is None:
            return None
        if not isinstance(origins, torch.Tensor):
            raise TypeError("tensor env_origins must be a torch.Tensor")
        if origins.dtype != torch.float32 or tuple(origins.shape) != (self._num_envs, 3):
            raise ValueError(f"tensor env_origins must be float32 with shape {(self._num_envs, 3)}")
        if not origins.is_contiguous():
            raise ValueError("tensor env_origins must be contiguous")
        if origins.device != self._torch_device:
            raise ValueError(f"tensor env_origins must live on {self._torch_device}")
        return origins


__all__ = ["OptixBatchRenderer"]
