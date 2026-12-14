# UniRaster

**面向 [UniSim](https://github.com/unilabsim/unisim) 的 SplitSpace 批量相机渲染插件 —— 支持 CUDA 与 Metal，无需图形管线。**

[PyPI](https://pypi.org/project/uniraster/) · [文档](docs/README.md) · [快速上手](docs/quickstart.md) · [安装指南](docs/installation.md) · [English](README.md)

[![PyPI 版本](https://img.shields.io/pypi/v/uniraster?color=blue)](https://pypi.org/project/uniraster/)
[![CI 状态](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg)](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml)
[![Python 版本](https://img.shields.io/pypi/pyversions/uniraster)](https://pypi.org/project/uniraster/)
[![许可证：Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

## 💡 概述

UniRaster 实现了 UniSim 的 `BatchRenderer` 契约：从单一标准视觉场景和批量刚体位姿出发，全程在 GPU 上输出多环境、多相机的 FP16 RGB-D 张量。静态几何一次烘焙成共享的场景胶囊（Scene Capsule），动态机器人、物体与智能体由纯 CUDA 或 Metal kernel 合成——无需 Vulkan、OpenGL、EGL 或硬件 RT Core。

## ✨ 亮点

- 🚀 **轻松安装** —— Python `3.11+` 下 `pip install uniraster` 即可使用，提供 Linux CUDA（`sm_80`–`sm_120`）与 macOS Metal 预编译包。
- 🖥️ **多平台支持** —— 覆盖 Linux 下的 NVIDIA 数据中心卡与 RTX 显卡、macOS 下的 Apple Silicon Mac，并为其他平台提供自动源码编译回退。
- ⚙️ **零图形管线** —— 原生支持数据中心卡（A100、H100、L40S）与 RTX 显卡，无需图形驱动或显示服务。
- 🌍 **一个场景，所有世界共用** —— 全部环境共享同一个只读 Scene Capsule。
- ⚡ **纯设备端热路径** —— 在调用方 stream 上输出持久化 `(num_envs, num_cameras, H, W, 4)` FP16 RGB-D，无主机回读。
- 🤖 **灵活场景** —— 支持平面、球体、立方体、圆柱、胶囊体、椭球与三角网格，支持固定/挂载相机与多智能体互遮挡。

## 📦 安装

```bash
uv pip install uniraster

uniraster info
uniraster smoke-test --num-envs 1024   # macOS 可加 --device metal
```

## 🚀 快速上手

```python
import uniraster
from unisim import PoseTensorView

# 冷路径：从 backend 投影标准视觉场景及其相机。
scene = backend.get_render_scene_description()
cameras = backend.get_render_cameras(("front",), width=128, height=128)
renderer = uniraster.create_batch_renderer(
    num_envs=64,
    num_cameras=1,
    width=128,
    height=128,
    device="cuda:0",
)

renderer.materialize(scene)
renderer.bind_pose_layout(scene.body_names)
renderer.bind_cameras(cameras)  # 烘焙共享 Scene Capsule

# 热路径：绑定仿真得到的刚体位姿，并在调用方的 stream 上渲染。
poses = backend.get_tracked_body_views(scene.body_names)
renderer.update_pose_tensor(PoseTensorView(scene.body_names, poses.pos_w, poses.quat_w))
result = renderer.render_tensor()
rgbd = result.rgbd  # [64, 1, 128, 128, 4]：RGB 位于 [0, 1]，第 4 通道为 z-depth（米）
```

相同行数的下一次调用会复用 `result.rgbd`，需要跨调用保留画面时请自行复制。上文的 `poses` 是以 `body_state_required=True` 创建的 MJWarp backend 返回的 tracked-body 视图，完整示例见 [`scripts/examples/unisim_mjwarp_render_smoke.py`](scripts/examples/unisim_mjwarp_render_smoke.py)。UniSim 将插件标记为 `available` 后，`unisim.create_batch_renderer("uniraster", ...)` 会分发到同一个渲染器。

## 🛠️ 开发

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen

uv run --frozen pytest
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy src/uniraster
uv run --frozen pyright
```

## 📚 文档

[快速上手](docs/quickstart.md) · [安装指南](docs/installation.md) · [仿真器适配](docs/adapters.md) · [场景胶囊](docs/scene_capsules.md) · [视觉域随机化](docs/visual_dr.md) · [架构设计](docs/architecture.md) · [示例](scripts/examples/README.md) · [发布流程](docs/releasing.md)

## 🙏 致谢与引用

UniRaster 的 SplitSpace 算子与原生 CUDA/Metal kernel 派生自 [SpatialRT](https://github.com/xkqin/SpatialRT)（[spatialrt.com](https://spatialrt.com)），并适配到 UniSim `BatchRenderer` 契约。若使用底层 SplitSpace 研究工作，请引用：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ 许可证

[Apache License 2.0](LICENSE)
