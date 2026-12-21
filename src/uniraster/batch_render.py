# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""UniSim batch-renderer plugin backed by the SplitSpace CUDA sensor."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from unisim.errors import BackendError
from unisim.perception.batch_render import (
    BatchRenderer,
    CameraSpec,
    RendererCapabilities,
    RenderSceneDescription,
    RenderTensorResult,
)
from unisim.perception.descriptors import PoseTensorView
from unisim.utils.math import np_quat_mul

from ._scene import convert_scene


@dataclass(frozen=True)
class _BoundCamera:
    spec: CameraSpec
    body_id: int
    offset_pos: np.ndarray
    offset_quat: np.ndarray


class SplitSpaceBatchRenderer(BatchRenderer):
    """Fixed-shape UniSim renderer with persistent CUDA output buffers."""

    renderer_type = "uniraster"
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
        camera_chunking="adaptive",
    )

    def __init__(
        self,
        num_envs: int = 1,
        num_cameras: int = 1,
        width: int = 64,
        height: int = 64,
        *,
        device: str = "cuda:0",
        face_res: int = 256,
        max_scratch_cams: int = 8192,
    ) -> None:
        for name, value in (
            ("num_envs", num_envs),
            ("num_cameras", num_cameras),
            ("width", width),
            ("height", height),
            ("face_res", face_res),
            ("max_scratch_cams", max_scratch_cams),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        device = str(device)
        if device != "cuda" and not device.startswith("cuda:"):
            raise ValueError(f"uniraster requires a CUDA device, got {device!r}")
        self._num_envs = num_envs
        self._num_cameras = num_cameras
        self._width = width
        self._height = height
        self._device = device
        self._face_res = face_res
        self._max_scratch_cams = max_scratch_cams
        self._scene: RenderSceneDescription | None = None
        self._cameras: tuple[_BoundCamera, ...] | None = None
        self._sensor: Any = None
        self._pose_pos: Any = None
        self._pose_quat: Any = None
        self._packed_poses: Any = None
        self._zero_origins: Any = None
        self._invalid_env_ids: Any = None
        self._tensor_layout: tuple[str, ...] | None = None
        self._tensor_pos: Any = None
        self._tensor_quat: Any = None
        self._far: Any = None
        self._camera_body_ids: Any = None
        self._camera_far_f32: Any = None
        self._camera_offset_pos: Any = None
        self._camera_offset_quat: Any = None
        self._all_cameras_fixed: bool = False
        self._fixed_bg_rgbd: Any = None
        self._tensor_results: dict[int, RenderTensorResult] = {}
        self._tensor_selection_results: dict[int, RenderTensorResult] = {}
        self._closed = False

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
            raise BackendError("uniraster batch renderer is already materialized")
        self._install(scene)

    def bind_pose_layout(self, body_names: Sequence[str]) -> None:
        scene = self._require_materialized()
        if self._tensor_layout is not None:
            raise BackendError("uniraster tensor pose layout is already bound")
        names = tuple(body_names)
        if names != scene.body_names:
            raise ValueError(f"tensor body_names must equal {scene.body_names}, got {names}")
        self._tensor_layout = names

    def update_pose_tensor(self, pose: PoseTensorView) -> None:
        import torch

        scene = self._require_materialized()
        if self._tensor_layout is None:
            raise BackendError("uniraster requires bind_pose_layout before update_pose_tensor")
        if not isinstance(pose, PoseTensorView):
            raise TypeError("pose must be a PoseTensorView")
        if pose.body_names != scene.body_names:
            raise ValueError(f"tensor pose body order must equal {scene.body_names}")
        self._validate_pose_tensor(pose.pos_w, "pos_w", (self._num_envs, scene.num_bodies, 3), torch)
        self._validate_pose_tensor(pose.quat_w, "quat_w", (self._num_envs, scene.num_bodies, 4), torch)
        self._tensor_pos = pose.pos_w
        self._tensor_quat = pose.quat_w

    def bind_cameras(self, cameras: Sequence[CameraSpec]) -> None:
        scene = self._require_materialized()
        specs = self._check_camera_binding(cameras)
        if len({float(spec.fov_y) for spec in specs}) != 1:
            raise ValueError("uniraster requires every bound camera to use the same fov_y")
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
        self._build_sensor(scene, tuple(bound))
        self._cameras = tuple(bound)

    def render_tensor(
        self,
        env_origins: Any | None = None,
        env_ids: Any | None = None,
    ) -> RenderTensorResult:
        import torch

        self._require_bound_cameras()
        if self._tensor_layout is None:
            raise BackendError("uniraster requires bind_pose_layout before render_tensor")
        origins = self._validate_tensor_origins(env_origins, torch)
        if env_ids is not None:
            if not isinstance(env_ids, torch.Tensor):
                raise TypeError("tensor env_ids must be a torch.Tensor")
            if env_ids.dtype != torch.int64 or env_ids.ndim != 1 or not env_ids.is_contiguous():
                raise TypeError("tensor env_ids must be a contiguous 1-D int64 tensor")
            if env_ids.device != self._sensor.dev:
                raise ValueError(f"tensor env_ids must live on {self._sensor.dev}")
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
            self._invalid_env_ids.logical_or_(invalid)
            safe_env_ids = env_ids.clamp(0, self._num_envs - 1)
        result = self._tensor_selection_results.get(rows)
        if result is None:
            result = RenderTensorResult(
                rgbd=torch.empty(
                    (rows, self._num_cameras, self._height, self._width, 4),
                    dtype=torch.float16,
                    device=self._sensor.dev,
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
        self._drop_sensor()
        self._scene = None
        self._cameras = None
        self._pose_pos = None
        self._pose_quat = None
        self._packed_poses = None
        self._zero_origins = None
        self._invalid_env_ids = None
        self._tensor_layout = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._tensor_results.clear()
        self._tensor_selection_results.clear()
        if invalid_env_ids:
            raise ValueError("prior render_tensor detected duplicate or out-of-range environment IDs")

    def _install(self, scene: RenderSceneDescription) -> None:
        import torch

        scene = self._require_scene_support(scene)
        self._drop_sensor()
        self._scene = scene
        self._cameras = None
        self._tensor_results.clear()
        self._tensor_selection_results.clear()
        self._tensor_layout = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._pose_pos = torch.zeros(
            (self._num_envs, scene.num_bodies, 3), dtype=torch.float32, device=self._device
        )
        self._pose_quat = torch.zeros(
            (self._num_envs, scene.num_bodies, 4), dtype=torch.float32, device=self._device
        )
        self._pose_quat[..., 0] = 1.0
        self._packed_poses = torch.empty(
            (self._num_envs, scene.num_bodies, 7), dtype=torch.float32, device=self._device
        )
        self._zero_origins = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
        self._invalid_env_ids = torch.zeros((), dtype=torch.bool, device=self._device)

    def _build_sensor(self, scene: RenderSceneDescription, cameras: tuple[_BoundCamera, ...]) -> None:
        self._drop_sensor()
        from .baker.mesh_baker import bake_capsule_from_mesh_gpu, bake_fixed_views_from_mesh_gpu
        from .sensors.config import SplitSpaceCameraCfg
        from .sensors.lightfield import SplitSpaceSensor

        converted = convert_scene(scene, tuple(camera.spec for camera in cameras))
        probes = np.asarray([camera.offset_pos for camera in cameras], dtype=np.float32)
        max_far = max(camera.spec.far for camera in cameras)
        all_fixed = all(camera.body_id < 0 for camera in cameras)
        with tempfile.TemporaryDirectory(prefix="uniraster-scene-") as directory:
            capsule = Path(directory) / "scene.npz"
            if converted.static_vertices.size and not all_fixed:
                bake_capsule_from_mesh_gpu(
                    converted.static_vertices,
                    converted.static_triangles,
                    probes,
                    capsule,
                    tri_colors_rgb=converted.static_triangle_colors,
                    face_res=self._face_res,
                    device=self._device,
                    cast_sun_shadows=False,
                    compute_esdf=False,
                    unisim_shading=True,
                )
            else:
                face_res = 8
                np.savez_compressed(
                    capsule,
                    probes_pos_m=probes,
                    probes_rgb_u8=np.zeros((len(probes), 6, face_res, face_res, 3), dtype=np.uint8),
                    probes_rad_cm=np.full(
                        (len(probes), 6, face_res, face_res), max_far * 100.0, dtype=np.float32
                    ),
                )
            cfg = SplitSpaceCameraCfg(
                capsule_path=capsule,
                width=self._width,
                height=self._height,
                fov_deg=cameras[0].spec.fov_y,
                offset_pos=(0.0, 0.0, 0.0),
                offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                max_depth_m=max_far,
                cams_per_world=self._num_cameras,
                max_scratch_cams=self._max_scratch_cams,
            )
            self._sensor = SplitSpaceSensor(
                cfg,
                self._num_envs * self._num_cameras,
                device=self._device,
                dynamic_meshes=converted.dynamic_meshes,
            )
        import torch

        self._far = torch.as_tensor(
            [camera.spec.far for camera in cameras], dtype=torch.float16, device=self._sensor.dev
        ).view(1, self._num_cameras, 1, 1, 1)
        self._camera_body_ids = torch.as_tensor(
            [camera.body_id for camera in cameras], dtype=torch.int32, device=self._sensor.dev
        ).contiguous()
        self._camera_far_f32 = torch.as_tensor(
            [float(camera.spec.far) for camera in cameras], dtype=torch.float32, device=self._sensor.dev
        ).contiguous()
        self._camera_offset_pos = torch.as_tensor(
            np.stack([camera.offset_pos for camera in cameras]),
            dtype=torch.float32,
            device=self._sensor.dev,
        ).contiguous()
        self._camera_offset_quat = torch.as_tensor(
            np.stack([camera.offset_quat for camera in cameras]),
            dtype=torch.float32,
            device=self._sensor.dev,
        ).contiguous()
        self._all_cameras_fixed = all_fixed
        if self._all_cameras_fixed:
            self._fixed_bg_rgbd = bake_fixed_views_from_mesh_gpu(
                converted.static_vertices,
                converted.static_triangles,
                converted.static_triangle_colors,
                np.stack([camera.offset_pos for camera in cameras]).astype(np.float32),
                np.stack([camera.offset_quat for camera in cameras]).astype(np.float32),
                np.asarray([float(camera.spec.far) for camera in cameras], dtype=np.float32),
                self._width,
                self._height,
                float(cameras[0].spec.fov_y),
                device=self._sensor.dev,
                cast_sun_shadows=False,
            )
        else:
            self._fixed_bg_rgbd = None
        self._tensor_results.clear()
        self._tensor_selection_results.clear()

    def _render_all(self, env_origins: Any) -> Any:
        self._require_bound_cameras()
        pos = self._tensor_pos if self._tensor_pos is not None else self._pose_pos
        quat = self._tensor_quat if self._tensor_quat is not None else self._pose_quat
        output = self._sensor.render_fused_batch(
            pos,
            quat,
            env_origins,
            self._camera_body_ids,
            self._camera_offset_pos,
            self._camera_offset_quat,
            self._camera_far_f32,
            self._packed_poses,
            self._num_envs,
            self._num_cameras,
            fixed_bg_rgbd_f16=self._fixed_bg_rgbd,
            all_cameras_fixed=self._all_cameras_fixed,
        ).view(self._num_envs, self._num_cameras, self._height, self._width, 4)
        return output

    def _camera_poses(
        self,
        cameras: tuple[_BoundCamera, ...],
        body_pos: Any,
        body_quat: Any,
        origins: Any,
    ) -> tuple[Any, Any]:
        """World pose of every camera of every environment, flattened camera-major.

        ``origins`` is the per-environment frame origin, ``(num_envs, 3)``. The
        scene is expressed relative to it, so a camera belongs to the frame it
        is fixed in: a mounted camera rides its body, and a fixed camera keeps
        its offset from the environment origin wherever that origin is.
        """
        import torch

        from .sensors.transforms import quat_mul_wxyz, quat_rotate_wxyz

        positions = []
        quaternions = []
        for camera_index, camera in enumerate(cameras):
            offset_pos = self._camera_offset_pos[camera_index]
            offset_quat = self._camera_offset_quat[camera_index]
            if camera.body_id < 0:
                position = origins + offset_pos.expand(self._num_envs, 3)
                quaternion = offset_quat.expand(self._num_envs, 4)
            else:
                mount_pos = body_pos[:, camera.body_id]
                mount_quat = body_quat[:, camera.body_id]
                position = mount_pos + quat_rotate_wxyz(mount_quat, offset_pos.expand(self._num_envs, 3))
                quaternion = quat_mul_wxyz(mount_quat, offset_quat)
            positions.append(position)
            quaternions.append(quaternion)
        return torch.stack(positions, dim=1).reshape(-1, 3), torch.stack(quaternions, dim=1).reshape(-1, 4)

    def _validate_pose_tensor(self, value: Any, name: str, shape: tuple[int, ...], torch: Any) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"tensor {name} must be a torch.Tensor")
        if value.dtype != torch.float32:
            raise TypeError(f"tensor {name} must have dtype float32")
        if tuple(value.shape) != shape:
            raise ValueError(f"tensor {name} must have shape {shape}, got {tuple(value.shape)}")
        if value.device != self._pose_pos.device:
            raise ValueError(f"tensor {name} must live on {self._pose_pos.device}")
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
        if origins.device != self._sensor.dev:
            raise ValueError(f"tensor env_origins must live on {self._sensor.dev}")
        return origins

    def _drop_sensor(self) -> None:
        if self._sensor is not None:
            cm_owner = getattr(self._sensor, "_cubemap_owner", None)
            if cm_owner is not None:
                cm_owner.close()
            owner = getattr(self._sensor, "_rgb_texture_owner", None)
            if owner is not None:
                owner.close()
        self._sensor = None
        self._far = None
        self._camera_body_ids = None
        self._camera_far_f32 = None
        self._camera_offset_pos = None
        self._camera_offset_quat = None
        self._all_cameras_fixed = False
        self._fixed_bg_rgbd = None

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("uniraster batch renderer is closed")

    def _require_materialized(self) -> RenderSceneDescription:
        self._require_open()
        if self._scene is None:
            raise BackendError("uniraster requires materialize before this operation")
        return self._scene

    def _require_bound_cameras(self) -> tuple[_BoundCamera, ...]:
        self._require_materialized()
        if self._cameras is None or self._sensor is None:
            raise BackendError("uniraster requires bind_cameras before rendering")
        return self._cameras


def create_batch_renderer(
    num_envs: int = 1,
    num_cameras: int = 1,
    width: int = 64,
    height: int = 64,
    *,
    backend: str = "splitspace",
    **kwargs: Any,
) -> BatchRenderer:
    """Construct the UniSim-discoverable renderer with the selected backend."""
    if backend == "optix":
        from .optix_render import OptixBatchRenderer

        return OptixBatchRenderer(num_envs, num_cameras, width, height, **kwargs)
    if backend != "splitspace":
        raise ValueError(f"unknown UniRaster backend {backend!r}; expected 'splitspace' or 'optix'")
    return SplitSpaceBatchRenderer(num_envs, num_cameras, width, height, **kwargs)


__all__ = ["SplitSpaceBatchRenderer", "create_batch_renderer"]
