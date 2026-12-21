#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Reproducible Single-GPU & Multi-GPU Throughput + VRAM Scaling Benchmark for UniRaster.

Usage:
  uv run python -m scripts.benchmarks.benchmark_throughput --resolutions 80 128 256 --max-envs 16384
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from uniraster import (
    DynamicMeshRegistry,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    build_demo_arena_capsule,
)


def run_single_gpu_sweep(
    device: str,
    resolutions: list[int],
    batch_sizes: list[int],
    cams_per_world: int,
    iters: int,
) -> list[dict]:
    dev = torch.device(device)
    cap_path = Path(tempfile.gettempdir()) / "uniraster_bench_arena.npz"
    if not cap_path.exists():
        build_demo_arena_capsule(cap_path, device=dev, face_res=192)

    reg = DynamicMeshRegistry()
    reg.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.95, 0.45, 0.12), name="manip_object")
    reg.add_cylinder_link(0.18, 0.48, color_rgb=(0.20, 0.72, 0.88), name="articulated_peer")

    rows: list[dict] = []
    print(f"\n=== UniRaster SplitSpace Benchmark on {torch.cuda.get_device_name(dev)} ===")
    print(
        f"{'Res':>9} | {'Envs (N*K)':>10} | {'K/World':>7} | {'Throughput (FPS)':>18} | {'Step Latency':>12} | {'Peak VRAM':>10}"
    )
    print("-" * 79)

    for res in resolutions:
        for n_cams in batch_sizes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

            cfg = SplitSpaceCameraCfg(
                capsule_path=cap_path,
                width=res,
                height=res,
                fov_deg=78.0,
                cams_per_world=cams_per_world,
            )
            sensor = SplitSpaceSensor(cfg=cfg, num_envs=n_cams, device=dev, dynamic_meshes=reg)
            n_worlds = sensor.num_worlds

            pos = torch.zeros((n_cams, 3), dtype=torch.float32, device=dev)
            pos[:, 0] = -1.2
            pos[:, 2] = 0.45
            quat = torch.zeros((n_cams, 4), dtype=torch.float32, device=dev)
            quat[:, 0] = 1.0

            links = torch.zeros((n_worlds, 2, 7), dtype=torch.float32, device=dev)
            links[:, 0, :3] = torch.tensor([1.1, 0.2, 0.18], device=dev)
            links[:, 0, 3] = 1.0
            links[:, 1, :3] = torch.tensor([1.6, -0.4, 0.24], device=dev)
            links[:, 1, 3] = 1.0

            for _ in range(15):
                sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
            torch.cuda.synchronize(dev)

            t0 = time.perf_counter()
            for _ in range(iters):
                sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0

            fps = (n_cams * iters) / dt
            step_ms = (dt / iters) * 1000.0
            vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)

            row = {
                "gpu": torch.cuda.get_device_name(dev),
                "resolution": f"{res}x{res}",
                "num_cams": n_cams,
                "cams_per_world": cams_per_world,
                "fps": round(fps, 1),
                "step_ms": round(step_ms, 3),
                "peak_vram_gib": round(vram_gib, 3),
            }
            rows.append(row)
            print(
                f"{res:4d}x{res:<4d} | {n_cams:10d} | {cams_per_world:7d} | {fps:18,.1f} | {step_ms:9.3f} ms | {vram_gib:6.2f} GiB"
            )
            del sensor
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="UniRaster Pure-CUDA SplitSpace Throughput Benchmark")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[80, 128, 256])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 256, 1024, 4096, 16384])
    parser.add_argument("--cams-per-world", type=int, default=1)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    rows = run_single_gpu_sweep(
        device=args.device,
        resolutions=args.resolutions,
        batch_sizes=args.batch_sizes,
        cams_per_world=args.cams_per_world,
        iters=args.iters,
    )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark receipt -> {out_p}")


if __name__ == "__main__":
    main()
