# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Pure Metal GPU batch benchmark for the four complex MuJoCo showcase scenes.

Run from the repository root after `uv sync --extra mujoco --extra media`:
    uv run --with imageio --with matplotlib python -m scripts.benchmarks.benchmark_mujoco_showcase

Only MTLCommandBuffer GPUStartTime/GPUEndTime is measured. Scene baking, MuJoCo
physics, pose/camera conversion, input upload, CPU waiting, and RGB-D readback are
outside the timed region. Every batch replicates the actual scene at t=3 seconds.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from scripts.benchmarks.benchmark_metal_pure_batch import PureRunner, estimate_memory, physical_memory
from scripts.examples.generate_mujoco_showcase import (
    FPS,
    PHYSICS_HZ,
    PROBE_FACE_RES,
    SUBSTEPS,
    apply_quadruped_controls,
    camera,
    chain_eye,
    chain_model,
    make_capsule,
    quadruped_eye,
    quadruped_model,
    quadruped_probe_positions,
    sample_frame_indices,
    warehouse_model,
    workcell_eye,
    workcell_model,
)
from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco, extract_mujoco_dynamic_meshes
from uniraster.sensors.metal import _MetalNative, _ptr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "mujoco_showcase_benchmark"
MIB = 1024**2
GIB = 1024**3
COLORS = {
    "workcell": "#df6846",
    "quadruped": "#21a179",
    "warehouse": "#3478c8",
    "chain": "#9b62c9",
}
LABELS = {
    "workcell": "Dual arms",
    "quadruped": "Quadruped",
    "warehouse": "Warehouse fleet",
    "chain": "Chain reaction",
}


def advance(model: Any, data: Any, control: Callable[[float], None], frames: int = 72) -> None:
    for i in range(frames):
        control(i / FPS)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)


def make_scene(name: str, frames: int, width: int, height: int) -> dict[str, Any]:
    del width, height  # Resolution is applied when each batch runner is created.
    if name == "workcell":
        model = workcell_model()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        def control(t: float) -> None:
            for arm, phase in ((0, 0.0), (6, math.pi)):
                data.ctrl[arm : arm + 6] = (
                    0.42 * math.sin(0.9 * t + phase),
                    0.62 * math.sin(1.1 * t + phase),
                    0.82 * math.sin(1.35 * t + 0.4 + phase),
                    1.1 * math.sin(1.6 * t + phase),
                    0.04 * math.sin(2.0 * t + phase),
                    -0.04 * math.sin(2.0 * t + phase),
                )

        advance(model, data, control)
        eye, quat = camera(workcell_eye(3.0), [0, 0, 0.82])
        probes = np.asarray([workcell_eye(i / FPS) for i in sample_frame_indices(frames)], dtype=np.float32)
        fov = 64
    elif name == "quadruped":
        model, data = quadruped_model()
        mujoco.mj_forward(model, data)
        probes = quadruped_probe_positions(model, data, frames)
        advance(model, data, lambda t: apply_quadruped_controls(data, t))
        torso = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "quadruped_torso")]
        eye, quat = camera(quadruped_eye(model, data, 3.0), torso + [0, 0, -0.12])
        fov = 62
    elif name == "warehouse":
        model = warehouse_model()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        def control(t: float) -> None:
            for robot in range(3):
                speed = 5.0 + 0.8 * math.sin(0.8 * t + robot)
                turn = 1.25 * math.sin(0.65 * t + robot * 1.8)
                data.ctrl[2 * robot : 2 * robot + 2] = (speed + turn, speed - turn)

        advance(model, data, control)
        chassis_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"robot_{i}_chassis") for i in range(3)
        ]
        center = data.xpos[chassis_ids].mean(axis=0)
        eye, quat = camera([2.8, -2.8, 3.0], center + [0, 0, 0.10])
        probes = np.asarray([[2.8, -2.8, 3.0]], dtype=np.float32)
        fov = 80
    elif name == "chain":
        model = chain_model()
        data = mujoco.MjData(model)
        for i in range(24):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"falling_{i}")
            joint_id = int(model.body_jntadr[body_id])
            dof = int(model.jnt_dofadr[joint_id])
            data.qvel[dof : dof + 6] = (0.10 * math.sin(i), 0.08 * math.cos(i), 0, 0.35, 0.25, 0.20)
        mujoco.mj_forward(model, data)
        advance(model, data, lambda _t: None)
        eye, quat = camera(chain_eye(3.0), [0, 0, 0.62])
        probes = np.asarray([chain_eye(i / FPS) for i in sample_frame_indices(frames)], dtype=np.float32)
        fov = 70
    else:
        raise ValueError(name)

    capsule_kind = {"quadruped": "arena", "chain": "steps"}.get(name, name)
    capsule = make_capsule(capsule_kind, probes)
    registry, body_ids = extract_mujoco_dynamic_meshes(model)
    mesh = registry.build_dict()
    with np.load(capsule, allow_pickle=False) as cap:
        probe_count = int(cap["probes_rgb_u8"].shape[0])
        face_size = int(cap["probes_rgb_u8"].shape[2])
    return {
        "name": name,
        "model": model,
        "data": data,
        "body_ids": body_ids,
        "eye": eye,
        "quat": quat,
        "capsule": capsule,
        "fov": fov,
        "vertices": int(mesh["num_verts"]),
        "triangles": int(mesh["num_tris"]),
        "links": int(mesh["num_links"]),
        "probes": probe_count,
        "face_size": face_size,
        "physics_time_s": 3.0,
    }


def make_runner(spec: dict[str, Any], envs: int, width: int, height: int) -> PureRunner:
    bridge = attach_uniraster_to_mujoco(
        spec["model"],
        spec["capsule"],
        num_envs=envs,
        width=width,
        height=height,
        fov_deg=spec["fov"],
        offset_pos=(0, 0, 0),
        device="metal",
    )
    sensor = bridge.sensor
    data = spec["data"]
    ids = spec["body_ids"]
    single = np.concatenate([data.xpos[ids], data.xquat[ids]], axis=-1).astype(np.float32)
    states = torch.from_numpy(np.repeat(single[None], envs, axis=0))
    poses = np.ascontiguousarray(sensor.convert_rh_links_to_cuda(states).numpy())
    cam = sensor.convert_rh_cam_to_cuda_deg(
        torch.from_numpy(np.asarray(spec["eye"], dtype=np.float32)).view(1, 3),
        torch.from_numpy(np.asarray(spec["quat"], dtype=np.float32)).view(1, 4),
    ).numpy()
    cams = np.ascontiguousarray(np.repeat(cam, envs, axis=0))
    native = sensor._native
    args = (
        native.handle,
        _ptr(sensor.v_pos),
        _ptr(sensor.v_nrm),
        _ptr(sensor.v_col),
        _ptr(sensor.v_link),
        _ptr(sensor.tris),
        _ptr(sensor.probes_pos),
        _ptr(sensor.probes_rgb),
        _ptr(sensor.probes_rad),
        _ptr(poses),
        _ptr(cams),
        _ptr(sensor.out_rgbd_np),
        sensor.P,
        sensor.S,
        envs,
        sensor.V,
        sensor.T,
        sensor.num_links,
        width,
        height,
        float(sensor.cfg.fov_deg),
        float(sensor.cfg.exposure_scale),
        int(sensor.cfg.contact_shadow),
        1,
        1,
    )

    def render() -> float:
        rc = native.lib.uniraster_metal_render_lightfield_batch(*args)
        native.check(rc, f"{spec['name']} pure render")
        return native.last_gpu_time_ms

    return PureRunner(render, bridge.close, sensor.out_rgbd_np)


def measure(
    spec: dict[str, Any],
    envs: int,
    width: int,
    height: int,
    warmup: int,
    iterations: int,
    memory: dict[str, int],
) -> dict[str, Any]:
    runner = make_runner(spec, envs, width, height)
    try:
        for _ in range(warmup):
            runner.render()
        samples = []
        for _ in range(iterations):
            gpu_ms = runner.render()
            if not math.isfinite(gpu_ms) or gpu_ms <= 0:
                raise AssertionError((spec["name"], envs, "invalid GPU timestamp", gpu_ms))
            samples.append(gpu_ms)
        expected_shape = (envs, height, width, 4)
        if runner.output.shape != expected_shape:
            raise AssertionError((spec["name"], envs, runner.output.shape))
        endpoints = runner.output[[0, -1]]
        if not np.isfinite(endpoints).all() or float(endpoints[..., 3].max()) <= 0:
            raise AssertionError((spec["name"], envs, "invalid RGB-D output"))
        mean_ms = statistics.fmean(samples)
        ordered = sorted(samples)
        return {
            "scene": spec["name"],
            "label": LABELS[spec["name"]],
            "envs": envs,
            "width": width,
            "height": height,
            "warmup": warmup,
            "iterations": iterations,
            "gpu_mean_ms": mean_ms,
            "gpu_median_ms": statistics.median(samples),
            "gpu_p95_ms": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
            "gpu_min_ms": min(samples),
            "gpu_std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "camera_fps_mean": envs * 1000.0 / mean_ms,
            "per_env_ms": mean_ms / envs,
            "megapixels_per_second": envs * width * height * 1000.0 / mean_ms / 1e6,
            "vertices": spec["vertices"],
            "triangles": spec["triangles"],
            "dynamic_links": spec["links"],
            "probes": spec["probes"],
            "probe_face_size": spec["face_size"],
            "memory": memory,
            "samples_ms": samples,
        }
    finally:
        runner.close()


def save_results(
    rows: list[dict[str, Any]], skipped: list[dict[str, Any]], environment: dict[str, Any]
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "pure_render.json").write_text(
        json.dumps(
            {
                "environment": environment,
                "results": rows,
                "skipped": skipped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fields = [key for key in rows[0] if key not in ("samples_ms", "memory")]
    fields += ["estimated_host_mib", "estimated_metal_mib", "estimated_total_with_margin_mib"]
    with (OUT_DIR / "pure_render.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in fields if key in row}
            flat.update(
                {
                    "estimated_host_mib": row["memory"]["host_bytes"] / MIB,
                    "estimated_metal_mib": row["memory"]["metal_bytes"] / MIB,
                    "estimated_total_with_margin_mib": row["memory"]["with_25pct_margin_bytes"] / MIB,
                }
            )
            writer.writerow(flat)

    batches = sorted({int(row["envs"]) for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    for scene in dict.fromkeys(row["scene"] for row in rows):
        series = sorted((row for row in rows if row["scene"] == scene), key=lambda row: row["envs"])
        x = [row["envs"] for row in series]
        mean = np.array([row["gpu_mean_ms"] for row in series])
        p95 = np.array([row["gpu_p95_ms"] for row in series])
        fps = np.array([row["camera_fps_mean"] for row in series])
        per_env = np.array([row["per_env_ms"] for row in series])
        memory = np.array([row["memory"]["with_25pct_margin_bytes"] / GIB for row in series])
        color, label = COLORS[scene], LABELS[scene]
        axes[0, 0].plot(x, mean, "o-", color=color, label=label)
        axes[0, 0].fill_between(x, mean, p95, color=color, alpha=0.10)
        axes[0, 1].plot(x, fps, "o-", color=color, label=label)
        axes[1, 0].plot(x, per_env, "o-", color=color, label=label)
        axes[1, 1].plot(x, memory, "o-", color=color, label=label)
    axes[0, 0].set_title("Pure Metal GPU batch latency")
    axes[0, 0].set_ylabel("milliseconds / batch (mean, band to P95)")
    axes[0, 1].set_title("Aggregate RGB-D render throughput")
    axes[0, 1].set_ylabel("camera frames / second")
    axes[1, 0].set_title("Amortized GPU cost")
    axes[1, 0].set_ylabel("milliseconds / environment")
    axes[1, 1].set_title("Estimated host + Metal memory (+25% margin)")
    axes[1, 1].set_ylabel("GiB")
    for axis in axes.flat:
        axis.set_xscale("log", base=2)
        axis.set_xticks(batches, [str(x) for x in batches])
        axis.set_xlabel("batch size (independent environments / cameras)")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    fig.suptitle(
        f"MuJoCo showcase pure Metal rendering | {environment['device']} | "
        f"{environment['render_resolution'][0]}x{environment['render_resolution'][1]} RGB-D | GPU timestamps"
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pure_render.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=list(LABELS), default=list(LABELS))
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=144)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--memory-budget-gb", type=float, default=None)
    args = parser.parse_args()

    probe = _MetalNative()
    device = probe.device_name
    recommended = probe.recommended_working_set
    probe.close()
    physical = physical_memory()
    automatic_budget = min(physical // 2, int(recommended * 0.75) if recommended else physical // 2)
    budget = int(args.memory_budget_gb * GIB) if args.memory_budget_gb is not None else automatic_budget
    environment = {
        "device": device,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "timing": "MTLCommandBuffer GPUEndTime - GPUStartTime",
        "included": "tile clear + camera build + vertex projection/shading + triangle binning + rasterization",
        "excluded": "scene baking + MuJoCo physics + pose/camera conversion + native upload + CPU wait + RGB-D readback",
        "render_resolution": [args.width, args.height],
        "physics_state_time_s": 3.0,
        "physics_hz": PHYSICS_HZ,
        "probe_face_resolution": PROBE_FACE_RES,
        "warmup": args.warmup,
        "iterations": args.iters,
        "physical_memory_bytes": physical,
        "metal_recommended_working_set_bytes": recommended,
        "memory_budget_bytes": budget,
        "memory_estimate_margin": 0.25,
    }
    print(
        f"{device} | physical={physical / GIB:.1f} GiB | Metal recommended={recommended / GIB:.1f} GiB | "
        f"preflight budget={budget / GIB:.1f} GiB",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for scene in args.scenes:
        spec = make_scene(scene, args.frames, args.width, args.height)
        print(
            f"[{scene}] vertices={spec['vertices']} triangles={spec['triangles']} links={spec['links']} "
            f"probes={spec['probes']}x{spec['face_size']}",
            flush=True,
        )
        for envs in args.batches:
            memory = estimate_memory(
                "lightfield",
                envs,
                args.width,
                args.height,
                spec["vertices"],
                spec["triangles"],
                spec["links"],
                spec["probes"],
                spec["face_size"],
            )
            estimate = memory["with_25pct_margin_bytes"]
            if estimate > budget:
                reason = {
                    "scene": scene,
                    "envs": envs,
                    "memory": memory,
                    "reason": f"Estimated {estimate / MIB:.1f} MiB exceeds {budget / MIB:.1f} MiB preflight budget",
                }
                skipped.append(reason)
                print(f"STOP {scene} envs={envs}: {reason['reason']}", flush=True)
                break
            try:
                row = measure(spec, envs, args.width, args.height, args.warmup, args.iters, memory)
            except RuntimeError as exc:
                skipped.append({"scene": scene, "envs": envs, "memory": memory, "reason": str(exc)})
                print(f"STOP {scene} envs={envs}: {exc}", flush=True)
                break
            rows.append(row)
            print(
                f"{scene:10s} batch={envs:4d} | GPU mean={row['gpu_mean_ms']:9.3f} ms | "
                f"P95={row['gpu_p95_ms']:9.3f} ms | {row['camera_fps_mean']:10.1f} camera FPS | "
                f"estimated={estimate / GIB:6.2f} GiB",
                flush=True,
            )
    if not rows:
        raise ValueError("No benchmark configurations selected")
    save_results(rows, skipped, environment)
    print(f"Saved showcase benchmark data and chart to {OUT_DIR}")


if __name__ == "__main__":
    main()
