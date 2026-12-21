# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Package version resolved from installed distribution metadata."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("uniraster")
except PackageNotFoundError:
    __version__ = "0.3.4"
