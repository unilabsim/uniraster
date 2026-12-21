# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""SplitSpace camera, mesh, and native sensor APIs."""

from __future__ import annotations

import importlib
from typing import Any

from .config import SplitSpaceCameraCfg
from .geometry import DynamicMeshRegistry
from .visual_dr import VisualDRCfg, VisualDRController

_LAZY_SENSORS = {
    "SplitSpaceSensor": (".lightfield", "SplitSpaceSensor"),
    "GBufferSplitSpaceSensor": (".gbuffer", "GBufferSplitSpaceSensor"),
    "MetalSplitSpaceSensor": (".metal", "MetalSplitSpaceSensor"),
    "MetalGBufferSplitSpaceSensor": (".metal", "MetalGBufferSplitSpaceSensor"),
}

__all__ = ["DynamicMeshRegistry", "SplitSpaceCameraCfg", "VisualDRCfg", "VisualDRController", *_LAZY_SENSORS]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_SENSORS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _LAZY_SENSORS[name]
    value = getattr(importlib.import_module(module_name, __package__), attribute)
    globals()[name] = value
    return value
