# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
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
    CameraAxes,
    CameraSpec,
    RendererCapabilities,
    RenderResult,
    RenderSceneDescription,
    RenderTensorResult,
)
from unisim.perception.descriptors import PoseTensorView
from unisim.utils.math import np_quat_mul

from ._scene import convert_scene

_ROS_TO_OPENGL = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64)
_POSE_RTOL = 1e-5
_POSE_ATOL = 1e-6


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
        supports_host_readback=True,
        supports_pose_sync=True,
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
        camera_axes=(CameraAxes.OPENGL, CameraAxes.ROS),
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
        face_res: int = 128,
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
        self._tensor_layout: tuple[str, ...] | None = None
        self._tensor_pos: Any = None
        self._tensor_quat: Any = None
        self._far: Any = None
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

    def update_pose(
        self,
        body_pos: np.ndarray,
        body_quat: np.ndarray,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        import torch

        scene = self._require_materialized()
        rows = self._resolve_selected_rows(env_ids)
        pos = np.asarray(body_pos, dtype=np.float64)
        quat = np.asarray(body_quat, dtype=np.float64)
        if pos.shape != (rows.size, scene.num_bodies, 3):
            raise ValueError(f"body_pos must have shape {(rows.size, scene.num_bodies, 3)}")
        if quat.shape != (rows.size, scene.num_bodies, 4):
            raise ValueError(f"body_quat must have shape {(rows.size, scene.num_bodies, 4)}")
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            raise ValueError("body poses must be finite")
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, rtol=_POSE_RTOL, atol=_POSE_ATOL):
            raise ValueError("body_quat requires unit wxyz quaternions")
        device = self._pose_pos.device
        row_tensor = torch.as_tensor(rows, dtype=torch.int64, device=device)
        self._pose_pos.index_copy_(
            0, row_tensor, torch.as_tensor(pos, dtype=torch.float32, device=device)
        )
        self._pose_quat.index_copy_(
            0, row_tensor, torch.as_tensor(quat, dtype=torch.float32, device=device)
        )
        self._tensor_pos = None
        self._tensor_quat = None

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
            if spec.axes == CameraAxes.ROS:
                offset_quat = np_quat_mul(offset_quat, _ROS_TO_OPENGL)
            bound.append(_BoundCamera(spec, body_id, offset_pos, offset_quat))
        self._build_sensor(scene, tuple(bound))
        self._cameras = tuple(bound)

    def render(
        self,
        env_ids: Sequence[int] | np.ndarray | None = None,
        env_origins: np.ndarray | None = None,
    ) -> RenderResult:
        import torch

        self._require_ready()
        rows = self._resolve_selected_rows(env_ids)
        origins = self._validate_host_origins(env_origins)
        origins_tensor = torch.as_tensor(origins, dtype=torch.float32, device=self._sensor.dev)
        rgbd = self._render_all(origins_tensor).detach().cpu().numpy().astype(np.float32)
        return RenderResult(rgbd=np.array(rgbd[rows], dtype=np.float32, copy=True))

    def render_tensor(
        self,
        env_origins: Any | None = None,
        env_ids: Any | None = None,
    ) -> RenderTensorResult:
        import torch

        self._require_ready()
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
        torch.index_select(full, 0, env_ids, out=result.rgbd)
        return result

    def rebuild(self, scene: RenderSceneDescription) -> None:
        self._require_open()
        self._install(scene)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._drop_sensor()
        self._scene = None
        self._cameras = None
        self._pose_pos = None
        self._pose_quat = None
        self._packed_poses = None
        self._zero_origins = None
        self._tensor_layout = None
        self._tensor_pos = None
        self._tensor_quat = None
        self._tensor_results.clear()
        self._tensor_selection_results.clear()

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
        self._zero_origins = torch.zeros(
            (self._num_envs, 3), dtype=torch.float32, device=self._device
        )

    def _build_sensor(
        self, scene: RenderSceneDescription, cameras: tuple[_BoundCamera, ...]
    ) -> None:
        self._drop_sensor()
        from .baker.mesh_baker import bake_capsule_from_mesh_gpu
        from .sensors.config import SplitSpaceCameraCfg
        from .sensors.lightfield import SplitSpaceSensor

        converted = convert_scene(scene, tuple(camera.spec for camera in cameras))
        probes = np.asarray([camera.offset_pos for camera in cameras], dtype=np.float32)
        max_far = max(camera.spec.far for camera in cameras)
        with tempfile.TemporaryDirectory(prefix="uniraster-scene-") as directory:
            capsule = Path(directory) / "scene.npz"
            if converted.static_vertices.size:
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
                )
            else:
                face_res = 8
                np.savez_compressed(
                    capsule,
                    probes_pos_m=probes,
                    probes_rgb_u8=np.zeros(
                        (len(probes), 6, face_res, face_res, 3), dtype=np.uint8
                    ),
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
                convention="opengl",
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

    def _render_all(self, env_origins: Any) -> Any:
        import torch

        cameras = self._require_bound_cameras()
        pos = self._tensor_pos if self._tensor_pos is not None else self._pose_pos
        quat = self._tensor_quat if self._tensor_quat is not None else self._pose_quat
        origins = self._zero_origins if env_origins is None else env_origins
        origins_per_camera = origins.repeat_interleave(self._num_cameras, dim=0)
        camera_pos, camera_quat = self._camera_poses(cameras, pos, quat, origins)
        cam_deg = self._sensor.convert_rh_cam_to_cuda_deg(
            camera_pos, camera_quat, origins_per_camera
        )
        packed_poses = None
        if self._sensor._has_user_dyn:
            packed_poses = self._packed_poses
            for axis in range(3):
                torch.sub(pos[..., axis], origins[:, None, axis], out=packed_poses[..., axis])
            packed_poses[..., 0].mul_(100.0)
            packed_poses[..., 1].mul_(-100.0)
            packed_poses[..., 2].mul_(100.0)
            packed_poses[..., 3] = -quat[..., 1]
            packed_poses[..., 4] = quat[..., 2]
            packed_poses[..., 5] = -quat[..., 3]
            packed_poses[..., 6] = quat[..., 0]
        output = self._sensor.render_raw_cuda(
            cam_deg,
            packed_poses,
            rgbd=True,
            cams_per_world=self._num_cameras,
        ).view(self._num_envs, self._num_cameras, self._height, self._width, 4)
        torch.minimum(output[..., 3:4], self._far, out=output[..., 3:4])
        return output

    def _camera_poses(
        self,
        cameras: tuple[_BoundCamera, ...],
        body_pos: Any,
        body_quat: Any,
        origins: Any,
    ) -> tuple[Any, Any]:
        import torch

        from .sensors.transforms import quat_mul_wxyz, quat_rotate_wxyz

        positions = []
        quaternions = []
        for camera in cameras:
            if camera.body_id < 0:
                position = torch.tensor(
                    camera.offset_pos, dtype=torch.float32, device=self._sensor.dev
                ).expand(self._num_envs, 3)
                quaternion = torch.tensor(
                    camera.offset_quat, dtype=torch.float32, device=self._sensor.dev
                ).expand(self._num_envs, 4)
            else:
                mount_pos = body_pos[:, camera.body_id]
                mount_quat = body_quat[:, camera.body_id]
                offset = torch.tensor(
                    camera.offset_pos, dtype=torch.float32, device=self._sensor.dev
                )
                position = mount_pos + quat_rotate_wxyz(mount_quat, offset)
                quaternion = quat_mul_wxyz(
                    mount_quat,
                    torch.tensor(camera.offset_quat, dtype=torch.float32, device=self._sensor.dev),
                )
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
            (stride, stride * extent)
            for extent, stride in zip(value.shape, strides)
            if extent > 1
        )
        previous_start = -1
        previous_stop = 1
        for start, stop in intervals:
            if start == previous_start or start < previous_stop:
                raise ValueError(f"tensor {name} has overlapping strides {strides}")
            previous_start, previous_stop = start, stop

    def _validate_host_origins(self, origins: np.ndarray | None) -> np.ndarray:
        if origins is None:
            return np.zeros((self._num_envs, 3), dtype=np.float32)
        origins = np.asarray(origins, dtype=np.float64)
        if origins.shape != (self._num_envs, 3):
            raise ValueError(f"env_origins must have shape {(self._num_envs, 3)}")
        if not np.isfinite(origins).all():
            raise ValueError("env_origins must be finite")
        return origins.astype(np.float32)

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
            owner = getattr(self._sensor, "_rgb_texture_owner", None)
            if owner is not None:
                owner.close()
        self._sensor = None
        self._far = None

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

    def _require_ready(self) -> None:
        self._require_bound_cameras()


def create_batch_renderer(
    num_envs: int = 1,
    num_cameras: int = 1,
    width: int = 64,
    height: int = 64,
    **kwargs: Any,
) -> BatchRenderer:
    """Construct the UniSim-discoverable SplitSpace batch renderer."""
    return SplitSpaceBatchRenderer(num_envs, num_cameras, width, height, **kwargs)


__all__ = ["SplitSpaceBatchRenderer", "create_batch_renderer"]
