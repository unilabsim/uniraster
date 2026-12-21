#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Render one public scene with SplitSpace and OptiX, then compare images and throughput."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from unisim.perception.batch_render import CameraSpec, RenderSceneDescription
from unisim.perception.descriptors import GeomType, PoseTensorView
from unisim.utils.math import np_quat_mul

import uniraster


def _look_at(position: list[float], target: list[float]) -> tuple[list[float], list[float]]:
    eye = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    matrix = np.stack([right, up, -forward], axis=1)
    trace = np.trace(matrix)
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quat = np.array(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quat = np.array(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quat = np.array(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return position, (quat / np.linalg.norm(quat)).tolist()


def _scene() -> tuple[RenderSceneDescription, np.ndarray, np.ndarray]:
    geom_types = (
        GeomType.PLANE,
        GeomType.BOX,
        GeomType.BOX,
        GeomType.BOX,
        GeomType.BOX,
        GeomType.SPHERE,
        GeomType.CAPSULE,
    )
    sizes = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.05, 0.5],
            [0.05, 4.0, 0.5],
            [0.5, 0.5, 0.25],
            [0.08, 0.08, 0.08],
            [0.1, 0.0, 0.0],
            [0.04, 0.15, 0.0],
        ]
    )
    local_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 2.5, 0.5],
            [2.5, 0.0, 0.5],
            [0.0, 0.0, 0.25],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    local_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(geom_types), 1))
    local_quat[-1] = [math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0]
    colors = np.array(
        [
            [0.35, 0.45, 0.35, 1.0],
            [0.8, 0.78, 0.72, 1.0],
            [0.72, 0.78, 0.8, 1.0],
            [0.55, 0.38, 0.24, 1.0],
            [1.0, 0.2, 0.15, 1.0],
            [0.15, 0.3, 1.0, 1.0],
            [0.2, 1.0, 0.2, 1.0],
        ],
        dtype=np.float32,
    )
    scene = RenderSceneDescription(
        body_names=("box_a", "ball_b", "rod_c"),
        geom_types=geom_types,
        geom_sizes=sizes,
        geom_local_pos=local_pos,
        geom_local_quat=local_quat,
        geom_body_ids=np.array([-1, -1, -1, -1, 0, 1, 2], dtype=np.intp),
        geom_colors=colors,
    )
    pos = np.array([[-0.3, 0.25, 0.6], [0.25, 0.2, 0.6], [0.0, -0.25, 0.54]], dtype=np.float32)
    quat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    return scene, pos, quat


def _camera(size: int) -> CameraSpec:
    position, quat = _look_at([0.0, -2.2, 1.6], [0.0, 0.0, 0.2])
    return CameraSpec(
        name="overview",
        width=size,
        height=size,
        fov_y=60.0,
        offset_pos=position,
        offset_quat=quat,
        far=20.0,
    )


def _renderer(backend: str, num_envs: int, size: int, scene: RenderSceneDescription, pos, quat):
    renderer = uniraster.create_batch_renderer(
        backend=backend,
        num_envs=num_envs,
        num_cameras=1,
        width=size,
        height=size,
        device="cuda:0",
    )
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((_camera(size),))
    positions = torch.as_tensor(pos, device="cuda").repeat(num_envs, 1, 1)
    quaternions = torch.as_tensor(quat, device="cuda").repeat(num_envs, 1, 1)
    renderer.update_pose_tensor(PoseTensorView(scene.body_names, positions, quaternions))
    return renderer


def _seconds_per_call(renderer, iterations: int) -> float:
    torch.cuda.synchronize()
    for _ in range(20):
        renderer.render_tensor()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        renderer.render_tensor()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iterations


def _save_rgbd(path: Path, rgbd: torch.Tensor) -> None:
    image = (rgbd[..., :3].float().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    Image.fromarray(image).save(path)


def _visual_comparison(scene, pos, quat, output_dir: Path, size: int) -> dict[str, float]:
    frames = {}
    for backend in ("splitspace", "optix"):
        renderer = _renderer(backend, 1, size, scene, pos, quat)
        frame = renderer.render_tensor().rgbd[0, 0].clone()
        _save_rgbd(output_dir / f"{backend}-rgb.png", frame)
        frames[backend] = frame.float().cpu().numpy()
        renderer.close()
    scale = 2
    margin = 24
    label_height = 34
    panel = size * scale
    canvas = Image.new("RGB", (margin * 4 + panel * 3, margin * 3 + (label_height + panel) * 2), "#11151b")
    draw = ImageDraw.Draw(canvas)
    for column, (backend, title) in enumerate(
        (("splitspace", "SpatialRT / SplitSpace"), ("optix", "UniRaster / OptiX"))
    ):
        rgb = Image.fromarray((frames[backend][..., :3].clip(0.0, 1.0) * 255.0).astype(np.uint8)).resize(
            (panel, panel), Image.Resampling.NEAREST
        )
        depth_values = frames[backend][..., 3]
        depth_image = np.zeros((*depth_values.shape, 3), dtype=np.uint8)
        valid = depth_values < 19.99
        normalized = np.clip(depth_values / 5.0, 0.0, 1.0)
        depth_image[..., 0] = (255.0 * (1.0 - normalized)).astype(np.uint8)
        depth_image[..., 1] = (180.0 * (1.0 - normalized)).astype(np.uint8)
        depth_image[..., 2] = (255.0 * normalized).astype(np.uint8)
        depth_image[~valid] = 0
        depth = Image.fromarray(depth_image).resize((panel, panel), Image.Resampling.NEAREST)
        x = margin + column * (panel + margin)
        for row, (label, image) in enumerate((("RGB", rgb), ("Planar depth", depth))):
            y = margin + row * (panel + label_height + margin)
            draw.text((x, y), f"{title}  |  {label}", fill="#f2f4f8")
            canvas.paste(image, (x, y + label_height))
    difference = np.abs(frames["splitspace"][..., :3] - frames["optix"][..., :3]).mean(axis=-1)
    heat = np.zeros((*difference.shape, 3), dtype=np.uint8)
    heat[..., 0] = np.clip(difference * 5.0, 0.0, 1.0) * 255.0
    heat[..., 1] = np.clip(difference * 2.0, 0.0, 1.0) * 180.0
    diff_image = Image.fromarray(heat).resize((panel, panel), Image.Resampling.NEAREST)
    x = margin * 3 + panel * 2
    y = margin
    draw.text((x, y), "Absolute RGB difference  |  5x gain", fill="#f2f4f8")
    canvas.paste(diff_image, (x, y + label_height))
    canvas.save(output_dir / "optix-splitspace-rgbd.png")
    return {
        "rgb_mae": float(np.abs(frames["splitspace"][..., :3] - frames["optix"][..., :3]).mean()),
        "depth_mae_m": float(np.abs(frames["splitspace"][..., 3] - frames["optix"][..., 3]).mean()),
    }


def _throughput_chart(results: list[dict], output_dir: Path) -> None:
    width, height = 1100, 620
    canvas = Image.new("RGB", (width, height), "#11151b")
    draw = ImageDraw.Draw(canvas)
    draw.text((42, 28), "Batch RGB-D throughput on RTX 4090 (128 x 128, one camera)", fill="#f2f4f8")
    left, top, right, bottom = 100, 100, 1040, 520
    max_fps = max(max(result["splitspace_fps"], result["optix_fps"]) for result in results)
    min_fps = min(min(result["splitspace_fps"], result["optix_fps"]) for result in results)
    log_min = math.floor(math.log10(max(min_fps, 1.0)))
    log_max = math.ceil(math.log10(max_fps))
    for exponent in range(log_min, log_max + 1):
        value = 10**exponent
        y = bottom - int((exponent - log_min) / max(log_max - log_min, 1) * (bottom - top))
        draw.line((left, y, right, y), fill="#343b47")
        draw.text((24, y - 8), f"{value:,} fps", fill="#aeb7c5")
    group_width = (right - left) / len(results)
    for index, result in enumerate(results):
        center = left + group_width * (index + 0.5)
        for offset, backend, color in ((-0.20, "splitspace", "#65b5f6"), (0.20, "optix", "#f29c63")):
            fps = result[f"{backend}_fps"]
            fraction = (math.log10(fps) - log_min) / max(log_max - log_min, 1)
            x0 = int(center + (offset - 0.14) * group_width)
            x1 = int(center + (offset + 0.14) * group_width)
            y = bottom - int(fraction * (bottom - top))
            draw.rectangle((x0, y, x1, bottom), fill=color)
            draw.text((x0, max(y - 24, top - 4)), f"{fps:,.0f}", fill="#f2f4f8")
        draw.text((int(center - 48), bottom + 20), f"{result['worlds']} worlds", fill="#f2f4f8")
    draw.rectangle((left, height - 56, left + 24, height - 36), fill="#65b5f6")
    draw.text((left + 34, height - 56), "SpatialRT / SplitSpace", fill="#f2f4f8")
    draw.rectangle((left + 280, height - 56, left + 304, height - 36), fill="#f29c63")
    draw.text((left + 314, height - 56), "UniRaster / OptiX", fill="#f2f4f8")
    canvas.save(output_dir / "optix-splitspace-throughput.png")


def _motion_poses(pos: np.ndarray, quat: np.ndarray, phase: float) -> tuple[np.ndarray, np.ndarray]:
    positions = pos.copy()
    positions[0] += [0.45 * math.sin(phase), 0.10 * math.cos(phase), -0.02 + 0.06 * math.sin(2.0 * phase)]
    positions[1] += [0.20 * math.cos(phase), 0.0, 0.15 + 0.20 * math.sin(2.0 * phase)]
    positions[2] += [0.35 * math.cos(phase), 0.12 * math.sin(phase), 0.08 + 0.08 * math.sin(3.0 * phase)]
    yaw = np.array([math.cos(phase), 0.0, 0.0, math.sin(phase)], dtype=np.float32)
    quaternions = quat.copy()
    quaternions[2] = np_quat_mul(yaw, quat[2])
    return positions, quaternions


def _video_comparison(scene, pos, quat, output_dir: Path, size: int, frames: int, fps: int) -> Path:
    renderers = {
        backend: _renderer(backend, 1, size, scene, pos, quat) for backend in ("splitspace", "optix")
    }
    output = output_dir / "optix-splitspace-motion.mp4"
    label_height = 36
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * size}x{size + label_height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for frame_index in range(frames):
            phase = 4.0 * math.pi * frame_index / max(frames - 1, 1)
            positions, quaternions = _motion_poses(pos, quat, phase)
            canvas = Image.new("RGB", (2 * size, size + label_height), "#11151b")
            draw = ImageDraw.Draw(canvas)
            seconds = frame_index / fps
            draw.text((12, 10), "SpatialRT / SplitSpace", fill="#f2f4f8")
            draw.text((size + 12, 10), f"UniRaster / OptiX  |  {seconds:.2f}s", fill="#f2f4f8")
            for column, backend in enumerate(("splitspace", "optix")):
                renderer = renderers[backend]
                renderer.update_pose_tensor(
                    PoseTensorView(
                        scene.body_names,
                        torch.as_tensor(positions, device="cuda").unsqueeze(0),
                        torch.as_tensor(quaternions, device="cuda").unsqueeze(0),
                    )
                )
                rgbd = renderer.render_tensor().rgbd[0, 0]
                rgb = (rgbd[..., :3].float().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb), (column * size, label_height))
            encoder.stdin.write(canvas.tobytes())
    for renderer in renderers.values():
        renderer.close()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--visual-size", type=int, default=384)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--video", action="store_true", help="render a moving side-by-side MP4 instead")
    parser.add_argument("--video-frames", type=int, default=96)
    parser.add_argument("--video-fps", type=int, default=24)
    parser.add_argument("--video-size", type=int, default=320)
    parser.add_argument("--output-dir", type=Path, default=Path("build/optix-comparison"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene, pos, quat = _scene()
    if args.video:
        output = _video_comparison(
            scene, pos, quat, args.output_dir, args.video_size, args.video_frames, args.video_fps
        )
        print(f"Wrote {output}")
        return
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "uniraster": uniraster.__version__,
        "visual": _visual_comparison(scene, pos, quat, args.output_dir, args.visual_size),
        "benchmark": [],
    }
    try:
        import warp_optix as wo

        report["optix_sdk"] = list(wo.native.version())
    except ImportError:
        report["optix_sdk"] = None
    for worlds in args.worlds:
        row = {"worlds": worlds}
        for backend in ("splitspace", "optix"):
            renderer = _renderer(backend, worlds, args.size, scene, pos, quat)
            seconds = _seconds_per_call(renderer, args.iters)
            row[f"{backend}_ms"] = 1e3 * seconds
            row[f"{backend}_fps"] = worlds / seconds
            renderer.close()
            print(
                f"{worlds:5d} worlds {backend:10s}: {row[f'{backend}_ms']:8.3f} ms/batch, "
                f"{row[f'{backend}_fps']:12.0f} frames/s"
            )
        row["splitspace_speedup"] = row["splitspace_fps"] / row["optix_fps"]
        report["benchmark"].append(row)
    _throughput_chart(report["benchmark"], args.output_dir)
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
