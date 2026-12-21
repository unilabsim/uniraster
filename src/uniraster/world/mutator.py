# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Runtime WorldMutator API for counterfactual spatial intervention and deterministic rollback.

Maintains a deterministic in-memory counterfactual delta log and compiles dynamic obstacles
directly into a `DynamicMeshRegistry` for pure-GPU `SplitSpace` rollouts, with sub-millisecond
deterministic rollback across N parallel worlds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _vec(x: Any, n: int) -> list[float]:
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"Expected finite {n}-element vector, got shape {v.shape}")
    return [float(val) for val in v]


def _procedural_obstacle_mesh_m(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Zero-dependency procedural obstacle meshes (meters, right-handed) for `crate`, `road_barrier`, `fence`, `traffic_cone`."""
    verts_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []
    v_off = 0

    def add_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> None:
        nonlocal v_off
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        bv = np.array(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float32,
        )
        bt = (
            np.array(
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
            + v_off
        )
        verts_list.append(bv)
        tris_list.append(bt)
        v_off += 8

    if kind == "crate":
        add_box(0.0, 0.0, 0.30, 0.60, 0.60, 0.60)
    elif kind == "road_barrier":
        add_box(0.0, 0.0, 0.12, 1.70, 0.52, 0.24)
        add_box(0.0, 0.0, 0.52, 1.70, 0.26, 0.56)
    elif kind == "fence":
        add_box(-0.95, 0.0, 0.55, 0.06, 0.06, 1.10)
        add_box(0.95, 0.0, 0.55, 0.06, 0.06, 1.10)
        add_box(0.0, 0.0, 1.04, 1.95, 0.05, 0.08)
        add_box(0.0, 0.0, 0.47, 1.95, 0.05, 0.08)
    elif kind == "traffic_cone":
        add_box(0.0, 0.0, 0.025, 0.36, 0.36, 0.05)
        add_box(0.0, 0.0, 0.35, 0.16, 0.16, 0.65)
    else:
        raise ValueError(f"Unsupported built-in obstacle kind {kind!r}")

    return np.concatenate(verts_list, axis=0), np.concatenate(tris_list, axis=0)


DEFAULT_OBSTACLE_COLORS: dict[str, tuple[float, float, float]] = {
    "road_barrier": (0.90, 0.28, 0.05),
    "traffic_cone": (0.96, 0.38, 0.06),
    "fence": (0.60, 0.63, 0.62),
    "crate": (0.50, 0.34, 0.17),
}


@dataclass
class MutationRecord:
    op: str
    target_id: str
    payload: dict[str, Any] = field(default_factory=dict)


class WorldMutator:
    """Counterfactual intervention & deterministic rollback controller.

    Maintains a deterministic in-memory counterfactual delta log and compiles dynamic obstacles
    directly into a `DynamicMeshRegistry` for pure-CUDA `SplitSpace` rollouts.
    """

    def __init__(self) -> None:
        self.history: list[MutationRecord] = []
        self._door_states: dict[str, str] = {}
        self._spawned_obstacles: list[dict[str, Any]] = []

    def mutate_furniture(
        self,
        site_id: str,
        target_id: str,
        pose: dict[str, Any] | None = None,
        color_rgb: tuple[float, float, float] | list[float] | None = None,
        scale: tuple[float, float, float] | list[float] | None = None,
        hidden: bool | None = None,
    ) -> dict[str, Any]:
        parts = target_id.split("/")
        if len(parts) != 3 or parts[0] != site_id:
            raise ValueError(f"Expected target_id '<site_id>/<group>/<index>', got {target_id!r}")
        args: dict[str, Any] = {"site": parts[0], "component": parts[1], "index": int(parts[2])}
        if pose:
            if "p" in pose:
                args["p"] = _vec(pose["p"], 3)
            if "q" in pose:
                args["q"] = _vec(pose["q"], 4)
        if scale is not None:
            args["scale"] = _vec(scale, 3)
        if color_rgb is not None:
            args["color_rgb"] = _vec(color_rgb, 3)
        if hidden is not None:
            args["hidden"] = bool(hidden)

        self.history.append(MutationRecord(op="mutate_furniture", target_id=target_id, payload=args))
        return {"ok": True, "op": "mutate_furniture", **args}

    def spawn_obstacle(
        self,
        kind: str,
        pos_m: tuple[float, float, float] | list[float],
        quat_wxyz: tuple[float, float, float, float] | list[float] = (1.0, 0.0, 0.0, 0.0),
        scale: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
        physics_mode: str = "static",
        mass_kg: float = 10.0,
        color_rgb: tuple[float, float, float] | list[float] | None = None,
    ) -> dict[str, Any]:
        if physics_mode not in {"static", "dynamic"} or not math.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("Invalid physics_mode or mass_kg")
        p_m = _vec(pos_m, 3)
        q_w = _vec(quat_wxyz, 4)
        sc = _vec(scale, 3)
        col = _vec(
            color_rgb if color_rgb is not None else DEFAULT_OBSTACLE_COLORS.get(kind, (0.6, 0.6, 0.6)), 3
        )

        rec: dict[str, Any] = {
            "id": f"obstacle_{len(self._spawned_obstacles)}",
            "kind": kind,
            "pos_m": p_m,
            "quat_wxyz": q_w,
            "scale": sc,
            "physics_mode": physics_mode,
            "mass_kg": float(mass_kg),
            "color_rgb": col,
        }
        self._spawned_obstacles.append(rec)
        self.history.append(MutationRecord(op="spawn_obstacle", target_id=rec["id"], payload=rec))
        return {"ok": True, **rec}

    def set_door_state(self, door_id: str, mode: str = "closed") -> dict[str, Any]:
        if mode not in {"open", "closed", "locked", "auto"}:
            raise ValueError(f"Unsupported door state {mode!r}")
        self._door_states[door_id] = mode
        self.history.append(MutationRecord(op="set_door_state", target_id=door_id, payload={"mode": mode}))
        return {"ok": True, "id": door_id, "mode": mode}

    def register_into_dynamic_meshes(self, registry: Any) -> list[np.ndarray]:
        """Appends all spawned obstacles into a `DynamicMeshRegistry` and returns their `[7]` world poses."""
        poses: list[np.ndarray] = []
        for obs in self._spawned_obstacles:
            vm, fm = _procedural_obstacle_mesh_m(obs["kind"])
            vm = vm * np.asarray(obs["scale"], dtype=np.float32)
            registry.add_link_mesh(vm, fm, color_rgb=tuple(obs["color_rgb"]), name=obs["id"])
            poses.append(np.array([*obs["pos_m"], *obs["quat_wxyz"]], dtype=np.float32))
        return poses

    def rollback(self) -> dict[str, Any]:
        """Deterministically wipes all runtime interventions, restoring the canonical pre-episode world."""
        n_mut = len(self.history)
        self.history.clear()
        self._door_states.clear()
        self._spawned_obstacles.clear()
        return {"ok": True, "rolled_back_mutations": n_mut}
