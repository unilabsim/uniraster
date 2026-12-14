# UniRaster Documentation

UniRaster renders photorealistic RGB-D for embodied AI without a graphics pipeline: one pure-CUDA operator, SplitSpace, draws every camera of thousands of worlds on one GPU.

## Getting started

- [Installation](installation.md): uv, pip, CMake, clusters without `nvcc`
- [Quickstart](quickstart.md): your first batch of frames in Python

## User guide

- [Simulator Adapters](adapters.md): any physics engine that gives link poses as a tensor, plus a MuJoCo demo
- [Scene Capsules](scene_capsules.md): the capsule format, and baking from meshes
- [Visual Domain Randomization](visual_dr.md): camera, material, light, tabletop, and RGB-D sensor DR on CUDA and Metal
- [SpatialWorld-Bench](spatialworld_bench.md): `WorldMutator` and the paired evaluation protocol

## Design

- [Architecture](architecture.md): how SplitSpace splits a frame, the four kernels, and the code layout
- [Releasing](releasing.md): reproducible uv builds and PyPI Trusted Publishing

## More

- [Examples](../scripts/examples/README.md)
