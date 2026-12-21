# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Unit tests for UniRaster core schema, capsule I/O, WorldMutator, mesh loaders, and CUDA operators."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import uniraster
from uniraster.world.capsule import SceneCapsule
from uniraster.world.mutator import WorldMutator


class TestUniRasterCoreCPU(unittest.TestCase):
    def test_version_and_lazy_exports(self) -> None:
        self.assertEqual(uniraster.__version__, "0.3.4")
        self.assertIn("SplitSpaceSensor", uniraster.__all__)

    def test_scene_capsule_roundtrip_and_summary(self) -> None:
        p_pos = np.array([[0.0, 0.0, 1.2], [2.0, -1.0, 1.2]], dtype=np.float32)
        p_rgb = np.full((2, 6, 32, 32, 3), 128, dtype=np.uint8)
        p_rad = np.full((2, 6, 32, 32), 350.0, dtype=np.float32)
        esdf = np.ones((8, 8, 6), dtype=np.float32) * 1.25
        bounds = np.array([-4.0, 4.0, -4.0, 4.0, 0.0, 3.0], dtype=np.float32)

        cap = SceneCapsule(p_pos, p_rgb, p_rad, esdf_m=esdf, esdf_bounds_m=bounds)
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "unit_capsule.npz"
            cap.save(out_file)
            loaded = SceneCapsule.load(out_file)
            summary = loaded.summary()
            self.assertEqual(summary.num_probes, 2)
            self.assertEqual(summary.face_res, 32)
            self.assertTrue(summary.has_esdf)
            self.assertEqual(summary.esdf_shape, (8, 8, 6))

    def test_world_mutator_intervention_and_deterministic_rollback(self) -> None:
        mut = WorldMutator()
        r1 = mut.spawn_obstacle("road_barrier", pos_m=(2.0, 0.5, 0.0))
        r2 = mut.set_door_state("room_01/door_north", mode="closed")
        r3 = mut.mutate_furniture(
            "room_01", "room_01/Layout_Chair/0", pose={"p": [1.0, 2.0, 0.0]}, hidden=False
        )
        self.assertTrue(r1["ok"] and r2["ok"] and r3["ok"])
        self.assertEqual(len(mut.history), 3)

        rb = mut.rollback()
        self.assertEqual(rb["rolled_back_mutations"], 3)
        self.assertEqual(len(mut.history), 0)

    def test_native_sources_and_sensor_modules_are_packaged(self) -> None:
        from importlib.resources import files

        from uniraster.sensors.constants import CUDA_MAX_GRID_Y, MAX_TILE_TRIS

        native_dir = files("uniraster").joinpath("_csrc")
        cu_text = native_dir.joinpath("splitspace_kernels.cu").read_text(encoding="utf-8")
        hip_text = native_dir.joinpath("splitspace_kernels.hip").read_text(encoding="utf-8")
        hip_header = native_dir.joinpath("splitspace_hip.h").read_text(encoding="utf-8")
        self.assertIn('#include "splitspace_hip.h"', hip_text)
        self.assertNotIn('#include "splitspace_kernels.h"', hip_text)
        self.assertIn("uniraster_cuda_render_batch_fused", hip_header)
        self.assertIn("hip/hip_runtime.h", hip_text)
        self.assertIn("k_raster_lightfield_tiles_v4", hip_text)
        self.assertIn("k_bin_triangles", hip_text)
        self.assertNotIn("splitspace_kernels.cu", hip_text)
        h_text = native_dir.joinpath("splitspace_kernels.h").read_text(encoding="utf-8")
        self.assertIn("uniraster_cuda_render_lightfield_batch", cu_text)
        self.assertIn("uniraster_cuda_render_gbuffer_batch", cu_text)
        self.assertIn("#define UNIRASTER_MAX_TILE_TRIS 4096", h_text)
        self.assertEqual(MAX_TILE_TRIS, 4096)
        self.assertEqual(CUDA_MAX_GRID_Y, 65535)


if __name__ == "__main__":
    unittest.main()
