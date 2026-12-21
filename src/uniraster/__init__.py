# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""UniRaster: Over 200x Acceleration for Photorealistic Embodied Simulation.

Top-level Python package exports. Uses PEP-562 lazy module resolution for GPU/torch submodules
so `import uniraster` and `uniraster.__version__` work cleanly even on CPU-only login nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__

#: The UniSim perception contract version this package is built against.
#: UniSim's plugin factory reads it before it constructs a renderer, refuses
#: a plugin built against another version, and only warns about a package that
#: declares none until UniSim 3.0.
UNISIM_PERCEPTION_CONTRACT_VERSION = 1

if TYPE_CHECKING:
    from .baker.mesh_baker import (
        bake_capsule_from_mesh_gpu,
        build_demo_arena_capsule,
        load_obj_or_stl_mesh,
        load_urdf_dynamic_links,
    )
    from .batch_render import SplitSpaceBatchRenderer, create_batch_renderer
    from .ops.compiler import ensure_uniraster_cuda_lib, ensure_uniraster_metal_lib, get_runtime_diagnostics
    from .ops.esdf import ESDFCollider
    from .optix_render import OptixBatchRenderer
    from .sensors import (
        DynamicMeshRegistry,
        GBufferSplitSpaceSensor,
        MetalGBufferSplitSpaceSensor,
        MetalSplitSpaceSensor,
        SplitSpaceCameraCfg,
        SplitSpaceSensor,
        VisualDRCfg,
    )
    from .world.capsule import SceneCapsule
    from .world.mutator import WorldMutator

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Core CUDA operators & ESDF
    "ensure_uniraster_cuda_lib": (".ops.compiler", "ensure_uniraster_cuda_lib"),
    "ensure_uniraster_metal_lib": (".ops.compiler", "ensure_uniraster_metal_lib"),
    "get_runtime_diagnostics": (".ops.compiler", "get_runtime_diagnostics"),
    "create_batch_renderer": (".batch_render", "create_batch_renderer"),
    "SplitSpaceBatchRenderer": (".batch_render", "SplitSpaceBatchRenderer"),
    "OptixBatchRenderer": (".optix_render", "OptixBatchRenderer"),
    "ESDFCollider": (".ops.esdf", "ESDFCollider"),
    "DynamicMeshRegistry": (".sensors", "DynamicMeshRegistry"),
    "SplitSpaceCameraCfg": (".sensors", "SplitSpaceCameraCfg"),
    "VisualDRCfg": (".sensors", "VisualDRCfg"),
    "SplitSpaceSensor": (".sensors", "SplitSpaceSensor"),
    "GBufferSplitSpaceSensor": (".sensors", "GBufferSplitSpaceSensor"),
    "MetalSplitSpaceSensor": (".sensors", "MetalSplitSpaceSensor"),
    "MetalGBufferSplitSpaceSensor": (".sensors", "MetalGBufferSplitSpaceSensor"),
    # Scene Capsules & WorldMutator
    "SceneCapsule": (".world.capsule", "SceneCapsule"),
    "WorldMutator": (".world.mutator", "WorldMutator"),
    # Non-RTX GPU Bakers
    "load_obj_or_stl_mesh": (".baker.mesh_baker", "load_obj_or_stl_mesh"),
    "load_urdf_dynamic_links": (".baker.mesh_baker", "load_urdf_dynamic_links"),
    "bake_capsule_from_mesh_gpu": (".baker.mesh_baker", "bake_capsule_from_mesh_gpu"),
    "build_demo_arena_capsule": (".baker.mesh_baker", "build_demo_arena_capsule"),
}

__all__: list[str] = ["UNISIM_PERCEPTION_CONTRACT_VERSION", "__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __package__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
