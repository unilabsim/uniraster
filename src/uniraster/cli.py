# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""UniRaster Command-Line Interface (`uniraster info`, `compile`, `inspect`, `smoke-test`, `benchmark`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from ._version import __version__


def _cmd_info(_args: argparse.Namespace) -> int:
    from .ops.compiler import get_runtime_diagnostics

    diag = {"uniraster_version": __version__, **get_runtime_diagnostics()}
    print(json.dumps(diag, indent=2))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    if str(args.device).lower().startswith("metal"):
        from .ops.compiler import ensure_uniraster_metal_lib

        t0 = time.perf_counter()
        so_path = ensure_uniraster_metal_lib(force_recompile=args.force)
        print(
            f"[UniRaster] Compiled SplitSpace Metal library in {time.perf_counter() - t0:.2f}s -> {so_path}"
        )
    else:
        from .ops.compiler import ensure_uniraster_cuda_lib

        t0 = time.perf_counter()
        so_path = ensure_uniraster_cuda_lib(device=args.device, force_recompile=args.force)
        print(
            f"[UniRaster] Compiled & staged SplitSpace CUDA library in {time.perf_counter() - t0:.2f}s -> {so_path}"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .world.capsule import SceneCapsule

    cap = SceneCapsule.load(args.capsule)
    print(json.dumps(cap.summary().__dict__, indent=2))
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    import torch

    from .baker.mesh_baker import build_demo_arena_capsule
    from .sensors import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor

    dev = torch.device(args.device)
    print(f"[UniRaster v{__version__}] Running GPU smoke test on {torch.cuda.get_device_name(dev)}...")

    cap_path = Path(tempfile.gettempdir()) / "uniraster_smoke_arena.npz"
    t0 = time.perf_counter()
    build_demo_arena_capsule(cap_path, device=dev, face_res=160)
    print(f"  [1/3] Baked 16-probe 360-deg RGB-D + 3D-ESDF arena capsule in {time.perf_counter() - t0:.2f}s")

    reg = DynamicMeshRegistry()
    reg.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.95, 0.45, 0.12), name="target_cube")
    reg.add_cylinder_link(0.18, 0.45, color_rgb=(0.18, 0.72, 0.88), name="peer_robot")

    cfg = SplitSpaceCameraCfg(capsule_path=cap_path, width=128, height=128, fov_deg=78.0)
    sensor = SplitSpaceSensor(cfg=cfg, num_envs=args.num_envs, device=dev, dynamic_meshes=reg)

    pos = torch.zeros((args.num_envs, 3), dtype=torch.float32, device=dev)
    pos[:, 0] = -1.2
    pos[:, 2] = 0.42
    quat = torch.zeros((args.num_envs, 4), dtype=torch.float32, device=dev)
    quat[:, 0] = 1.0

    links = torch.zeros((args.num_envs, 2, 7), dtype=torch.float32, device=dev)
    links[:, 0, :3] = torch.tensor([1.0, 0.2, 0.18], device=dev)
    links[:, 0, 3] = 1.0
    links[:, 1, :3] = torch.tensor([1.5, -0.4, 0.25], device=dev)
    links[:, 1, 3] = 1.0

    rgbd = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    for _ in range(9):
        rgbd = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    torch.cuda.synchronize(dev)

    t1 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        rgbd = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t1
    fps = (args.num_envs * iters) / dt
    clr = sensor.query_esdf_clearance_m(pos[:4])
    vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)

    print(
        f"  [2/3] Output RGB-D shape={tuple(rgbd.shape)} dtype={rgbd.dtype} mean_depth={float(rgbd[..., 3].mean()):.2f}m"
    )
    print(
        f"  [3/3] Throughput ({args.num_envs} envs @ 128x128): {fps:,.1f} FPS/GPU | Peak VRAM: {vram_gib:.2f} GiB | ESDF={clr.cpu().tolist()}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="uniraster", description="UniRaster Pure-CUDA Embodied Interaction Engine CLI"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Print UniRaster version, CUDA compiler, and GPU diagnostics")

    p_comp = sub.add_parser("compile", help="Compile the SplitSpace CUDA or Metal native library")
    p_comp.add_argument("--device", default="cuda:0")
    p_comp.add_argument("--force", action="store_true")

    p_insp = sub.add_parser("inspect", help="Validate and inspect a UniRaster Scene Capsule (.npz)")
    p_insp.add_argument("capsule", help="Path to .npz scene capsule")

    p_smk = sub.add_parser(
        "smoke-test", help="Bake a synthetic arena capsule and benchmark pure-CUDA SplitSpace FPS"
    )
    p_smk.add_argument("--device", default="cuda:0")
    p_smk.add_argument("--num-envs", type=int, default=1024)

    args = parser.parse_args()
    if args.command == "info":
        return _cmd_info(args)
    if args.command == "compile":
        return _cmd_compile(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "smoke-test":
        return _cmd_smoke_test(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
