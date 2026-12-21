# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Decode and validate the generated MP4 files, then save a mid-frame contact sheet."""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "metal_videos"
NAMES = ["standalone_lightfield", "standalone_gbuffer", "mujoco_rigid_bodies", "mujoco_articulated_arm"]


def validate(name: str, expected_frames: int = 96) -> tuple[dict[str, object], np.ndarray | None]:
    path = OUT_DIR / f"{name}.mp4"
    reader = imageio.get_reader(path)
    count = 0
    samples: dict[int, np.ndarray] = {}
    rgb_means: list[float] = []
    rgb_stds: list[float] = []
    try:
        meta = reader.get_meta_data()
        for i, frame in enumerate(reader):
            if i in (0, expected_frames // 2, expected_frames - 1):
                samples[i] = np.asarray(frame).copy()
            if name != "metal_mujoco_showcase":
                rgb = np.asarray(frame)[30:222, :256].astype(np.float32)
                rgb_means.append(float(rgb.mean()))
                rgb_stds.append(float(rgb.std()))
            count = i + 1
    finally:
        reader.close()
    assert count == expected_frames, (name, count)
    assert len(samples) == 3, (name, samples.keys())
    assert abs(float(meta["fps"]) - 24) < 1e-6, (name, meta)
    assert abs(float(meta["duration"]) - 4.0) < 0.05, (name, meta)
    motion = float(np.abs(samples[0].astype(np.float32) - samples[expected_frames // 2]).mean())
    assert motion > 0.5, (name, "insufficient temporal change", motion)
    if rgb_means:
        assert min(rgb_means) > 3.0 and min(rgb_stds) > 5.0, (name, "black/flat RGB frame")
    result: dict[str, object] = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "frames": count,
        "fps": float(meta["fps"]),
        "duration_seconds": float(meta["duration"]),
        "resolution": list(meta["size"]),
        "codec": str(meta.get("codec", "unknown")),
        "first_to_mid_mean_abs_change": round(motion, 3),
    }
    if rgb_means:
        result["rgb_mean_range"] = [round(min(rgb_means), 3), round(max(rgb_means), 3)]
        result["rgb_std_min"] = round(min(rgb_stds), 3)
    return result, samples.get(expected_frames // 2)


def main() -> None:
    results = []
    mid_frames = []
    for name in [*NAMES, "metal_mujoco_showcase"]:
        result, mid = validate(name)
        results.append(result)
        if mid is not None and name != "metal_mujoco_showcase":
            mid_frames.append(mid)
        print(json.dumps(result), flush=True)
    top = np.concatenate(mid_frames[:2], axis=1)
    bottom = np.concatenate(mid_frames[2:], axis=1)
    Image.fromarray(np.concatenate([top, bottom], axis=0)).save(OUT_DIR / "metal_mujoco_contact_sheet.png")
    (OUT_DIR / "validation.json").write_text(
        json.dumps({"status": "passed", "videos": results}, indent=2), encoding="utf-8"
    )
    print("All video decode, duration, frame-count, content, and motion checks passed.")


if __name__ == "__main__":
    main()
