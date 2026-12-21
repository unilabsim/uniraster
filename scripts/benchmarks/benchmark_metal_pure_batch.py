# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Measure Metal GPU-only batch rendering from 8 through 1024 environments.

Run from the package directory:
    uv run python -m scripts.benchmarks.benchmark_metal_pure_batch

Samples come from MTLCommandBuffer.GPUStartTime/GPUEndTime. They include the tile
clear, camera construction, dynamic vertex projection/shading, triangle binning,
and rasterization. Python pose conversion, native input uploads, CPU waiting, and
RGB-D readback are excluded. MuJoCo uses the lightfield path after its untimed CPU
pose extraction, so it is not a separate GPU renderer in this benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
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

import uniraster
from scripts.benchmarks.benchmark_metal_batch import batch_states, dynamic_registry, lh_batch
from scripts.examples.generate_metal_videos import camera_pose, make_room_capsule
from uniraster.sensors import SplitSpaceCameraCfg
from uniraster.sensors.metal import _MetalNative, _ptr

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "metal_pure_benchmark"
MODES = ("lightfield", "gbuffer")
LABELS = {"lightfield": "Light-field (also MuJoCo GPU path)", "gbuffer": "G-buffer compositor"}
COLORS = {"lightfield": "#3478c8", "gbuffer": "#21a179"}
MIB = 1024**2
GIB = 1024**3


class PureRunner:
    def __init__(
        self,
        render: Callable[[], float],
        close: Callable[[], None],
        output: np.ndarray,
    ) -> None:
        self.render = render
        self.close = close
        self.output = output


def physical_memory() -> int:
    return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


def estimate_memory(
    mode: str,
    envs: int,
    width: int,
    height: int,
    vertices: int,
    triangles: int,
    links: int,
    probes: int,
    face_size: int,
) -> dict[str, int]:
    """Conservative host + native allocation estimate, before a 25% margin.

    The dominant term is the native fixed-capacity tile list: one 4096-int32
    allocation per 16x16 tile per environment. G-buffer backgrounds exist on the
    host and are duplicated into a native shared buffer for every render.
    """
    pixels = width * height
    tiles = math.ceil(width / 16) * math.ceil(height / 16)
    output = pixels * 4 * 2
    dynamic_mesh = vertices * (3 + 3 + 4 + 1) * 4 + triangles * 3 * 4
    capsule = probes * (3 * 4 + 6 * face_size * face_size * (3 + 4))
    poses = links * 7 * 4
    native_per_env = poses + 6 * 4 + 4 + 80 + vertices * 32 + tiles * 4 + tiles * 4096 * 4 + output
    host_per_env = output + 3 * poses + 6 * 4 + 7 * 4
    if mode == "gbuffer":
        background = pixels * (3 + 4)
        native_per_env += background
        host_per_env += background
    native = dynamic_mesh + capsule + envs * native_per_env
    host = dynamic_mesh + capsule + envs * host_per_env
    subtotal = native + host
    return {
        "host_bytes": host,
        "metal_bytes": native,
        "subtotal_bytes": subtotal,
        "with_25pct_margin_bytes": math.ceil(subtotal * 1.25),
    }


def make_runner(mode: str, envs: int, width: int, height: int, capsule: Path) -> PureRunner:
    eye, _quat, basis = camera_pose(np.array([2.65, -2.65, 1.65]), np.array([0, 0, 0.48]))
    states = batch_states(envs)
    poses = np.ascontiguousarray(lh_batch(states))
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
    cams = np.ascontiguousarray(np.repeat(cam, envs, axis=0))

    if mode == "lightfield":
        sensor = uniraster.SplitSpaceSensor(
            SplitSpaceCameraCfg(capsule, width=width, height=height, fov_deg=74, offset_pos=(0, 0, 0)),
            envs,
            device="metal",
            dynamic_meshes=dynamic_registry(),
        )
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
            native.check(rc, "lightfield pure render")
            return native.last_gpu_time_ms

        return PureRunner(render, sensor.close, sensor.out_rgbd_np)

    bg_rgb = np.empty((envs, height, width, 3), dtype=np.uint8)
    bg_rgb[...] = (90, 110, 130)
    bg_depth = np.full((envs, height, width), 500.0, dtype=np.float32)
    sensor = uniraster.GBufferSplitSpaceSensor(
        dynamic_registry(),
        bg_rgb,
        bg_depth,
        envs,
        fov_deg=74,
        device="metal",
    )
    native = sensor._native
    args = (
        native.handle,
        _ptr(sensor.v_pos),
        _ptr(sensor.v_nrm),
        _ptr(sensor.v_col),
        _ptr(sensor.v_link),
        _ptr(sensor.tris),
        _ptr(sensor.bg_rgb),
        _ptr(sensor.bg_depth),
        _ptr(poses),
        _ptr(cams),
        _ptr(sensor.bg_indices),
        _ptr(sensor.out_rgbd_np),
        envs,
        sensor.B,
        sensor.V,
        sensor.T,
        sensor.num_links,
        width,
        height,
        sensor.fov_deg,
        sensor.exposure_scale,
        1,
        sensor.cams_per_world,
    )

    def render() -> float:
        rc = native.lib.uniraster_metal_render_gbuffer_batch(*args)
        native.check(rc, "G-buffer pure render")
        return native.last_gpu_time_ms

    return PureRunner(render, sensor.close, sensor.out_rgbd_np)


def measure(
    mode: str,
    envs: int,
    width: int,
    height: int,
    capsule: Path,
    warmup: int,
    iterations: int,
    memory: dict[str, int],
) -> dict[str, Any]:
    runner = make_runner(mode, envs, width, height, capsule)
    try:
        for _ in range(warmup):
            runner.render()
        samples = []
        for _ in range(iterations):
            gpu_ms = runner.render()
            if not math.isfinite(gpu_ms) or gpu_ms <= 0:
                raise AssertionError((mode, envs, "invalid GPU timestamp", gpu_ms))
            samples.append(gpu_ms)
        if runner.output.shape != (envs, height, width, 4):
            raise AssertionError((mode, envs, runner.output.shape))
        if not np.isfinite(runner.output).all() or float(runner.output[..., 3].max()) <= 0:
            raise AssertionError((mode, envs, "invalid RGB-D output"))
        mean_ms = statistics.fmean(samples)
        ordered = sorted(samples)
        return {
            "mode": mode,
            "label": LABELS[mode],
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
            "memory": memory,
            "samples_ms": samples,
        }
    finally:
        runner.close()


def save_results(
    rows: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    environment: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"environment": environment, "results": rows, "skipped": skipped}
    (OUT_DIR / "pure_render.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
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

    env_counts = sorted({int(row["envs"]) for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    for mode in dict.fromkeys(row["mode"] for row in rows):
        series = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["envs"])
        x = [row["envs"] for row in series]
        mean = np.array([row["gpu_mean_ms"] for row in series])
        p95 = np.array([row["gpu_p95_ms"] for row in series])
        fps = np.array([row["camera_fps_mean"] for row in series])
        per_env = np.array([row["per_env_ms"] for row in series])
        memory = np.array([row["memory"]["with_25pct_margin_bytes"] / MIB for row in series])
        color, label = COLORS[mode], LABELS[mode]
        axes[0, 0].plot(x, mean, "o-", color=color, label=label)
        axes[0, 0].fill_between(x, mean, p95, color=color, alpha=0.12)
        axes[0, 1].plot(x, fps, "o-", color=color, label=label)
        axes[1, 0].plot(x, per_env, "o-", color=color, label=label)
        axes[1, 1].plot(x, memory, "o-", color=color, label=label)
    axes[0, 0].set_title("Pure Metal GPU batch latency")
    axes[0, 0].set_ylabel("milliseconds / batch (mean, band to P95)")
    axes[0, 1].set_title("Aggregate GPU render throughput")
    axes[0, 1].set_ylabel("camera frames / second")
    axes[1, 0].set_title("Amortized GPU cost")
    axes[1, 0].set_ylabel("milliseconds / environment")
    axes[1, 1].set_title("Estimated host + Metal memory (+25% margin)")
    axes[1, 1].set_ylabel("MiB")
    for axis in axes.flat:
        axis.set_xscale("log", base=2)
        axis.set_xticks(env_counts, [str(x) for x in env_counts])
        axis.set_xlabel("environments / cameras")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    fig.suptitle(
        f"UniRaster pure Metal rendering | {environment['device']} | "
        f"{args.width}x{args.height} RGB-D | GPU timestamps"
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pure_render.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=40)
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
        "excluded": "Python/NumPy conversion + native input upload + CPU wait + RGB-D readback + MuJoCo mj_step",
        "mujoco_note": "MuJoCo CPU pose extraction feeds the same lightfield GPU path; no separate pure-GPU mode exists.",
        "render_resolution": [args.width, args.height],
        "warmup": args.warmup,
        "iterations": args.iters,
        "dynamic_links": 3,
        "scene_probes": 25,
        "cubemap_face_resolution": 64,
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

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    capsule = make_room_capsule(OUT_DIR / "pure_room_25x64.npz")
    registry = dynamic_registry().build_dict()
    with np.load(capsule, allow_pickle=False) as data:
        probes = int(data["probes_rgb_u8"].shape[0])
        face_size = int(data["probes_rgb_u8"].shape[2])
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for mode in args.modes:
        for envs in args.envs:
            memory = estimate_memory(
                mode,
                envs,
                args.width,
                args.height,
                int(registry["num_verts"]),
                int(registry["num_tris"]),
                int(registry["num_links"]),
                probes,
                face_size,
            )
            estimate = memory["with_25pct_margin_bytes"]
            if estimate > budget:
                reason = {
                    "mode": mode,
                    "envs": envs,
                    "memory": memory,
                    "reason": f"Estimated {estimate / MIB:.1f} MiB exceeds {budget / MIB:.1f} MiB preflight budget",
                }
                skipped.append(reason)
                print(f"STOP {mode} envs={envs}: {reason['reason']}", flush=True)
                break
            row = measure(mode, envs, args.width, args.height, capsule, args.warmup, args.iters, memory)
            rows.append(row)
            print(
                f"{mode:10s} env={envs:4d} | GPU mean={row['gpu_mean_ms']:8.3f} ms | "
                f"P95={row['gpu_p95_ms']:8.3f} ms | {row['camera_fps_mean']:10.1f} camera FPS | "
                f"estimated={estimate / MIB:8.1f} MiB",
                flush=True,
            )
    if not rows:
        raise ValueError("No benchmark configurations selected")
    save_results(rows, skipped, environment, args)
    print(f"Saved pure-GPU benchmark data and chart to {OUT_DIR}")


if __name__ == "__main__":
    main()
