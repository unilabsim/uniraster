# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Synchronous batch-render benchmark for the native UniRaster Metal backend.

Example:
    uv run python -m scripts.benchmarks.benchmark_metal_batch

The measured region includes high-level pose conversion, shared-buffer uploads,
Metal command execution, waitUntilCompleted, and RGB-D readback. MuJoCo mj_step
and background G-buffer generation are deliberately outside the timed region.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

import uniraster
from scripts.examples.generate_metal_videos import camera_pose, make_room_capsule, uv_sphere
from scripts.examples.mujoco_demo import attach_uniraster_to_mujoco
from uniraster.sensors import DynamicMeshRegistry, SplitSpaceCameraCfg

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "metal_benchmark"
MODES = ("lightfield", "gbuffer", "mujoco")
LABELS = {
    "lightfield": "Standalone light-field",
    "gbuffer": "Standalone G-buffer",
    "mujoco": "MuJoCo CPU adapter",
}
COLORS = {"lightfield": "#3478c8", "gbuffer": "#21a179", "mujoco": "#df6846"}


def dynamic_registry() -> DynamicMeshRegistry:
    reg = DynamicMeshRegistry()
    reg.add_box_link((0.48, 0.48, 0.48), color_rgb=(0.90, 0.16, 0.10), name="red_box")
    vertices, faces = uv_sphere(0.32, rings=12, sectors=20)
    reg.add_link_mesh(vertices, faces, color_rgb=(0.12, 0.78, 0.32), roughness=0.25, name="green_sphere")
    reg.add_cylinder_link(0.24, 0.80, color_rgb=(0.12, 0.38, 0.92), name="blue_cylinder")
    return reg


def batch_states(n: int) -> np.ndarray:
    states = np.zeros((n, 3, 7), dtype=np.float32)
    states[..., 6] = 1.0
    for i in range(n):
        phase = i * 0.17
        states[i, 0, :3] = (-1.0 + 0.08 * math.sin(phase), -0.45, 0.28)
        states[i, 1, :3] = (0.2 + 0.06 * math.cos(phase), 0.45, 0.34)
        states[i, 2, :3] = (0.95, -0.25 + 0.05 * math.sin(phase), 0.43)
    return states


def lh_batch(states: np.ndarray) -> np.ndarray:
    pos = states[..., :3]
    q = states[..., 3:7]
    return np.stack(
        [
            pos[..., 0] * 100,
            -pos[..., 1] * 100,
            pos[..., 2] * 100,
            -q[..., 1],
            q[..., 2],
            -q[..., 3],
            q[..., 0],
        ],
        axis=-1,
    ).astype(np.float32)


class BenchmarkRunner:
    def __init__(
        self, render: Callable[[], torch.Tensor], close: Callable[[], None], device_name: str, library: str
    ) -> None:
        self.render = render
        self.close = close
        self.device_name = device_name
        self.library = library


def make_runner(mode: str, batch: int, width: int, height: int, capsule: Path) -> BenchmarkRunner:
    eye, quat, basis = camera_pose(np.array([2.65, -2.65, 1.65]), np.array([0, 0, 0.48]))
    states = batch_states(batch)
    if mode == "lightfield":
        sensor = uniraster.SplitSpaceSensor(
            SplitSpaceCameraCfg(capsule, width=width, height=height, fov_deg=74, offset_pos=(0, 0, 0)),
            batch,
            device="metal",
            dynamic_meshes=dynamic_registry(),
        )
        eye_t = torch.from_numpy(np.repeat(eye[None], batch, axis=0))
        quat_t = torch.from_numpy(np.repeat(quat[None], batch, axis=0))
        states_t = torch.from_numpy(states)

        def render() -> torch.Tensor:
            return sensor.render_from_isaac_states(eye_t, quat_t, dynamic_link_states_w=states_t)

        return BenchmarkRunner(render, sensor.close, sensor.device_name, str(sensor._native.lib_path))

    if mode == "gbuffer":
        bg_rgb = np.empty((batch, height, width, 3), dtype=np.uint8)
        bg_rgb[..., :] = (90, 110, 130)
        bg_depth = np.full((batch, height, width), 500.0, dtype=np.float32)
        sensor = uniraster.GBufferSplitSpaceSensor(
            dynamic_registry(), bg_rgb, bg_depth, batch, fov_deg=74, device="metal"
        )
        fwd, right, up = basis
        cam = np.array(
            [
                [
                    eye[0] * 100,
                    -eye[1] * 100,
                    eye[2] * 100,
                    math.degrees(math.asin(float(fwd[2]))),
                    math.degrees(math.atan2(float(-fwd[1]), float(fwd[0]))),
                    math.degrees(math.atan2(float(-right[2]), float(up[2]))),
                ]
            ],
            dtype=np.float32,
        )
        cams = np.repeat(cam, batch, axis=0)
        poses = lh_batch(states)

        def render() -> torch.Tensor:
            return sensor.render(poses, cams)

        return BenchmarkRunner(render, sensor.close, sensor.device_name, str(sensor._native.lib_path))

    if mode == "mujoco":
        model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="4 4 0.1"/>
            <body name="red_box" pos="-1 -0.45 0.28"><freejoint/><geom type="box" size="0.24 0.24 0.24" rgba="0.9 0.16 0.1 1"/></body>
            <body name="green_sphere" pos="0.2 0.45 0.34"><freejoint/><geom type="sphere" size="0.32" rgba="0.12 0.78 0.32 1"/></body>
            <body name="blue_cylinder" pos="0.95 -0.25 0.43"><freejoint/><geom type="cylinder" size="0.24 0.4" rgba="0.12 0.38 0.92 1"/></body>
          </worldbody>
        </mujoco>
        """)
        data_list = [mujoco.MjData(model) for _ in range(batch)]
        for i, data in enumerate(data_list):
            mujoco.mj_resetData(model, data)
            for link in range(3):
                data.qpos[link * 7 : link * 7 + 3] = states[i, link, :3]
            mujoco.mj_forward(model, data)
        bridge = attach_uniraster_to_mujoco(
            model,
            capsule,
            num_envs=batch,
            width=width,
            height=height,
            fov_deg=74,
            offset_pos=(0, 0, 0),
            device="metal",
        )

        def render() -> torch.Tensor:
            return bridge.render_mjdata_batch(data_list, cam_pos_w=eye, cam_quat_wxyz=quat)

        return BenchmarkRunner(
            render, bridge.close, bridge.sensor.device_name, str(bridge.sensor._native.lib_path)
        )
    raise ValueError(mode)


def measure(
    mode: str, batch: int, width: int, height: int, capsule: Path, warmup: int, iterations: int
) -> tuple[dict[str, Any], BenchmarkRunner]:
    runner = make_runner(mode, batch, width, height, capsule)
    for _ in range(warmup):
        runner.render()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        result = runner.render()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    if tuple(result.shape) != (batch, height, width, 4):
        raise AssertionError((mode, batch, result.shape))
    if not torch.isfinite(result.float()).all():
        raise AssertionError((mode, batch, "non-finite output"))
    if float(result[..., 3].max()) <= 0:
        raise AssertionError((mode, batch, "empty depth"))
    mean_ms = statistics.fmean(samples)
    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    row: dict[str, Any] = {
        "mode": mode,
        "label": LABELS[mode],
        "batch": batch,
        "width": width,
        "height": height,
        "warmup": warmup,
        "iterations": iterations,
        "latency_mean_ms": mean_ms,
        "latency_median_ms": statistics.median(samples),
        "latency_p95_ms": p95,
        "latency_min_ms": min(samples),
        "latency_std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "camera_fps_mean": batch * 1000.0 / mean_ms,
        "camera_fps_median": batch * 1000.0 / statistics.median(samples),
        "per_camera_ms": mean_ms / batch,
        "megapixels_per_second": batch * width * height * 1000.0 / mean_ms / 1e6,
        "depth_mean_m": float(result[..., 3].float().mean()),
        "samples_ms": samples,
    }
    return row, runner


def save_results(rows: list[dict[str, Any]], runner: BenchmarkRunner, args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    environment = {
        "device": runner.device_name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "native_library": runner.library,
        "timed_region": "pose conversion + shared upload + Metal compute + waitUntilCompleted + RGB-D readback",
        "excluded": "MuJoCo mj_step, scene baking, and G-buffer background generation",
        "render_resolution": [args.width, args.height],
        "warmup": args.warmup,
        "iterations": args.iters,
        "dynamic_links": 3,
        "scene_probes": 25,
        "cubemap_face_resolution": 64,
        "output": "float16 RGB-D on CPU",
    }
    (OUT_DIR / "batch_render.json").write_text(
        json.dumps({"environment": environment, "results": rows}, indent=2), encoding="utf-8"
    )
    fields = [key for key in rows[0] if key != "samples_ms"]
    with (OUT_DIR / "batch_render.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})

    batches = sorted({int(row["batch"]) for row in rows})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for mode in dict.fromkeys(row["mode"] for row in rows):
        series = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["batch"])
        color = COLORS[mode]
        label = LABELS[mode]
        mean = np.array([row["latency_mean_ms"] for row in series])
        p95 = np.array([row["latency_p95_ms"] for row in series])
        fps = np.array([row["camera_fps_mean"] for row in series])
        per_cam = np.array([row["per_camera_ms"] for row in series])
        axes[0].plot(batches, mean, "o-", color=color, label=label)
        axes[0].fill_between(batches, mean, p95, color=color, alpha=0.12)
        axes[1].plot(batches, fps, "o-", color=color, label=label)
        axes[2].plot(batches, per_cam, "o-", color=color, label=label)
    axes[0].set_title("Synchronous batch latency")
    axes[0].set_ylabel("milliseconds / batch (mean, band to P95)")
    axes[1].set_title("Aggregate render throughput")
    axes[1].set_ylabel("camera frames / second")
    axes[2].set_title("Amortized cost")
    axes[2].set_ylabel("milliseconds / camera")
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(batches, [str(x) for x in batches])
        axis.set_xlabel("batch size (independent worlds/cameras)")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    fig.suptitle(
        f"UniRaster Metal batch-render benchmark | {runner.device_name} | {args.width}x{args.height} RGB-D"
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "batch_render.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    capsule = make_room_capsule(OUT_DIR / "benchmark_room_25x64.npz")
    rows: list[dict[str, Any]] = []
    runner: BenchmarkRunner | None = None
    for mode in args.modes:
        for batch in args.batches:
            row, runner = measure(mode, batch, args.width, args.height, capsule, args.warmup, args.iters)
            rows.append(row)
            print(
                f"{mode:10s} batch={batch:3d} | mean={row['latency_mean_ms']:8.3f} ms | "
                f"P95={row['latency_p95_ms']:8.3f} ms | {row['camera_fps_mean']:9.1f} camera FPS",
                flush=True,
            )
            runner.close()
    if not rows or runner is None:
        raise ValueError("No benchmark configurations selected")
    save_results(rows, runner, args)
    print(f"Saved benchmark data and chart to {OUT_DIR}")


if __name__ == "__main__":
    main()
