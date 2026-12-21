# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Consumer conformance with the UniSim perception contract (#632).

UniRaster runs through ``PerceptionStack``, the frozen reference consumer of
UniSim, against the frozen contract vectors with the real CUDA renderer. The
same public code binds it to every producer: the reference producer without
an engine is out of reach for a CUDA-only renderer, so the slices here are
MuJoCo (``HOST_BRIDGE``, a CPU packet published to CUDA) and MJWarp
(``DEVICE_RESIDENT``, an aliased device-resident pose view), plus the engine
that serves no render projection, which must be refused before anything is
constructed. The vectors cover body order, the quaternion convention, static
and dynamic rows, selected rows, reset, rebuild, the device declaration,
close, and a fixed camera following its environment frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the uniraster renderer needs a CUDA device", allow_module_level=True)

import unisim  # noqa: E402
from unisim.conformance import assert_perception_stack_conformance  # noqa: E402
from unisim.errors import UnsupportedCapabilityError  # noqa: E402
from unisim.perception import CONTRACT_QPOS, CONTRACT_SCENE_XML  # noqa: E402
from unisim.perception.stack import PerceptionStack  # noqa: E402
from unisim.scene import SceneCfg  # noqa: E402

import uniraster  # noqa: E402

COUNT = len(CONTRACT_QPOS)
#: The image size of the frozen render vectors.
IMAGE_SIZE = 64
DEVICE = "cuda:0"


def _renderer():
    """Build UniRaster's renderer through the UniSim plugin factory."""

    def build(scene):
        return unisim.create_batch_renderer(
            "uniraster",
            num_envs=COUNT,
            num_cameras=1,
            width=IMAGE_SIZE,
            height=IMAGE_SIZE,
            device=DEVICE,
        )

    return build


def _state_callables(backend, device: str = "cpu"):
    """Commit contract joint coordinates through the public tensor state path.

    ``device`` is where the backend's state tensors live: the host for a
    ``HOST_BRIDGE`` backend, the device for a ``DEVICE_RESIDENT`` one.
    """
    widths = backend.get_public_state_widths()
    columns = np.asarray(backend.get_joint_state_qpos_indices(("slide", "yaw")), dtype=np.intp)

    def commit(rows: np.ndarray, contract: np.ndarray | None) -> None:
        qpos = torch.zeros((rows.size, widths.nq), dtype=torch.float32, device=device)
        if contract is not None:
            qpos[:, torch.from_numpy(columns).to(device)] = torch.tensor(
                contract, dtype=torch.float32, device=device
            )
        qvel = torch.zeros((rows.size, widths.nv), dtype=torch.float32, device=device)
        backend.set_state_tensor(torch.tensor(rows, dtype=torch.int64, device=device), qpos, qvel)

    def set_qpos(contract: np.ndarray) -> None:
        commit(np.arange(COUNT), contract)

    def reset(env_ids: np.ndarray | None) -> None:
        commit(np.arange(COUNT) if env_ids is None else np.asarray(env_ids), None)

    return set_qpos, reset


def _write_contract_scene(tmp_path: Path) -> Path:
    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    return model_path


def test_plugin_declares_the_perception_contract_version() -> None:
    from unisim.manifest import find_plugin_spec
    from unisim.perception.batch_render import BATCH_RENDERER_SPECS

    assert uniraster.UNISIM_PERCEPTION_CONTRACT_VERSION == unisim.PERCEPTION_CONTRACT_VERSION
    # UniSim can describe the plugin without importing it, and nothing blocks it.
    spec = find_plugin_spec(BATCH_RENDERER_SPECS, "batch renderer", "uniraster")
    described = unisim.describe_plugin(spec, kind="batch renderer")
    assert described.status == "available"
    assert described.installed_version == uniraster.__version__
    assert described.blocker is None
    assert described.creatable


def test_mujoco_host_bridge_packet_on_cuda(tmp_path: Path) -> None:
    """A HOST_BRIDGE pose block published on CUDA drives the renderer."""
    pytest.importorskip("mujoco")
    pytest.importorskip("mjbatch")
    from unisim import MuJoCoBackend

    backend = MuJoCoBackend(
        SceneCfg(model_file=str(_write_contract_scene(tmp_path))),
        num_envs=COUNT,
        sim_dt=0.01,
        base_name="base",
        add_body_sensors=True,
    )
    try:
        backend.materialize()
        assert_perception_stack_conformance(
            backend, *_state_callables(backend), renderer=_renderer(), device=DEVICE
        )
    finally:
        backend.close()


def test_mjwarp_device_resident_on_cuda(tmp_path: Path) -> None:
    """An ALIASED device-resident pose view drives the renderer without a transfer."""
    pytest.importorskip("mujoco")
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("warp")
    scene = SceneCfg(model_file=str(_write_contract_scene(tmp_path)))
    backend = unisim.create_backend("mjwarp", scene, num_envs=COUNT, sim_dt=0.01, body_state_required=True)
    try:
        assert backend.get_tensor_execution() is unisim.TensorExecution.DEVICE_RESIDENT
        assert_perception_stack_conformance(
            backend,
            *_state_callables(backend, DEVICE),
            renderer=_renderer(),
            device=DEVICE,
        )
    finally:
        backend.close()


def test_an_engine_without_a_render_projection_is_refused_before_construction(
    tmp_path: Path,
) -> None:
    """Motrix serves no visual scene; the stack refuses it before it builds a renderer."""
    pytest.importorskip("motrixsim")
    from unisim import MotrixBackend

    backend = MotrixBackend(SceneCfg(str(_write_contract_scene(tmp_path))), num_envs=COUNT, sim_dt=0.002)
    built = []
    try:

        def factory(scene):
            built.append(scene)
            raise AssertionError("the renderer must not be constructed")

        with pytest.raises(UnsupportedCapabilityError, match="render_scene"):
            PerceptionStack(backend, renderer=factory, device="cpu")
        assert not built
    finally:
        backend.close()
