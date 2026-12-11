<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/uniraster-logo-dark.svg">
    <img alt="UniRaster" src="docs/assets/logos/uniraster-logo-light.svg" width="45%">
  </picture>
</p>

<p align="center"><b>面向 UniSim 的开箱即用 SplitSpace 批量 RGB-D 渲染插件 —— 支持 CUDA 与 Metal，无需图形管线</b></p>

<p align="center">
  <a href="https://pypi.org/project/uniraster/"><img alt="PyPI 版本" src="https://img.shields.io/pypi/v/uniraster?color=blue"></a>
  <a href="https://github.com/unilabsim/uniraster/actions/workflows/ci.yml"><img alt="CI 状态" src="https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/uniraster/"><img alt="Python 版本" src="https://img.shields.io/pypi/pyversions/uniraster"></a>
  <a href="LICENSE"><img alt="许可证：Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-yellow.svg"></a>
</p>

<p align="center">
  📦&nbsp;<a href="https://pypi.org/project/uniraster/">PyPI</a> &nbsp;·&nbsp;
  📚&nbsp;<a href="docs/README.md">文档</a> &nbsp;·&nbsp;
  🚀&nbsp;<a href="docs/quickstart.md">快速上手</a> &nbsp;·&nbsp;
  🛠️&nbsp;<a href="docs/installation.md">安装指南</a> &nbsp;·&nbsp;
  🏗️&nbsp;<a href="docs/architecture.md">架构</a> &nbsp;·&nbsp;
  🌍&nbsp;<a href="README.md">English</a>
</p>

## 💡 概述

UniRaster 把单一标准视觉场景和批量刚体位姿，在一张 GPU 上直接转换为多环境、多相机的 RGB-D 画面，供 [UniSim](https://github.com/unilabsim/unisim) 使用：不需要 Vulkan、OpenGL、EGL，也不需要硬件 RT Core。

物理后端早已能在 GPU 上同时推进成千上万个世界，拖慢训练的是相机。UniRaster 基于 SpatialRT 的 **SplitSpace** 算子实现了 UniSim 的 `BatchRenderer` 契约：静态世界只需一次烘焙成只读场景胶囊（Scene Capsule），供所有环境共享；机器人、物体和其他智能体等动态几何在同一组原生 CUDA 或 Metal kernel 中直接合成到背景上。

## ✨ 核心亮点

- 🚀 **PyPI 预编译开箱即用。** Linux x86_64（NVIDIA `sm_80`–`sm_120`，静态链接 CUDA 12.8 运行时，无需 `nvcc`）与 macOS（`universal2` Metal 后端）安装后立即可用；其他平台会在首次启动 GPU 时自动编译包内原生源码。
- ⚙️ **零图形管线。** 纯 CUDA C++（`sm_80+`）与原生 Metal compute——在无 RT Core 的数据中心卡（A100、A800、H100、H800、L40S）与 RTX 卡上均可运行，无需图形驱动或显示服务。
- 🌍 **一个场景胶囊，所有世界共用。** 静态几何只烘焙一次并跨环境共享，动态刚体在同一批次中通过光栅化与深度测试合成到背景上。
- ⚡ **纯设备端 UniSim 生命周期。** 在调用方当前 stream 上输出持久化的 `(num_envs, num_cameras, height, width, 4)` FP16 RGB-D 视图，预分配位姿 scratch，渲染热路径零 host 回读。
- 🤖 **丰富基元与多相机视图。** 支持平面、球体、立方体、圆柱、胶囊体、椭球与三角网格，支持单刚体多 geom、固定或挂载刚体的 OpenGL 相机，以及多智能体互相遮挡。
- 🧭 **内置空间工具。** 继承 SpatialRT 的场景胶囊烘焙器、精确欧氏距离变换（Exact-EDT）3D-ESDF 净空查询，以及支持确定性场景编辑与回滚的 `WorldMutator`。

## 📦 安装

需要 Python `3.11+`；使用 CUDA 后端时需要支持 CUDA 的 PyTorch：

```bash
uv pip install uniraster
```

验证安装并运行快速 GPU 基准测试（macOS 上可加 `--device metal`）：

```bash
uniraster info
uniraster smoke-test --num-envs 1024
```

开发时请连同固定版本的 UniSim 契约子模块一起克隆：

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

如果克隆时没有带子模块，请先运行 `git submodule update --init --recursive`，再执行 `uv sync`。

## 🚀 快速上手

UniSim 后端提供独立的视觉场景和相机描述，渲染器不需要任何仿真器私有 model 或 data 对象。

```python
from unisim import PoseTensorView, create_batch_renderer

renderer = create_batch_renderer(
    "uniraster",
    num_envs=64,
    num_cameras=1,
    width=128,
    height=128,
    device="cuda:0",
)
scene = backend.get_render_scene_description()
cameras = backend.get_render_cameras(("front",), width=128, height=128)

renderer.materialize(scene)                  # 冷路径
renderer.bind_pose_layout(scene.body_names) # 冷路径
renderer.bind_cameras(cameras)               # 冷路径：构建 capsule
renderer.update_pose_tensor(
    PoseTensorView(scene.body_names, body_pos_w, body_quat_w)
)
result = renderer.render_tensor(env_origins=env_origins)
rgbd = result.rgbd  # [64, 1, 128, 128, 4]，CUDA 上的 FP16
```

RGB 通道位于 `[0, 1]`，最后一个通道是以米为单位的 z-depth。`result.rgbd` 由渲染器持有，下一次相同行数的调用会复用它；需要跨调用保留图像时，消费方应自行复制。明确不支持 NumPy 位姿更新和 host 图像读回；位姿、环境原点、行选择和输出在渲染热路径中始终留在 GPU。

工厂形式要求所用 UniSim 版本的 `BATCH_RENDERER_SPECS` 已将 `uniraster` 标记为 available。本包始终提供直接入口：

```python
import uniraster

renderer = uniraster.create_batch_renderer(
    num_envs=64, num_cameras=1, width=128, height=128, device="cuda:0"
)
```

## 🧩 当前边界

UniRaster 遵循 UniSim 的单一 canonical 场景契约，不支持的能力会明确报错：

- 不支持逐环境场景 variant、视觉 domain randomization、透明度和相机自遮挡过滤。
- 同一次绑定的一组相机必须使用相同的垂直 FOV。
- UniSim 适配层目前只支持 CUDA，不声明 CUDA Graph capture。
- 静态背景采用光场近似，动态几何通过光栅化和深度测试合成到背景上。
- Tensor `env_ids` 行选择会先渲染完整批次再选取结果，小批次选择不会减少 kernel 工作量。重复或越界 ID 在 GPU 上校验，并在 `close()` 冷路径边界报告。

## 📚 文档

- 🛠️ [安装指南](docs/installation.md)
- 🚀 [快速上手](docs/quickstart.md)
- 🧩 [仿真器适配](docs/adapters.md)
- 🧊 [场景胶囊](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [架构设计](docs/architecture.md)
- 📦 [发布流程](docs/releasing.md)
- 🧪 [示例](scripts/examples/README.md)

## 🤝 开发与贡献

```bash
uv sync --frozen
uv run --frozen pytest
uv run --frozen ruff check .
uv build
uv run --frozen twine check dist/*
```

测试覆盖场景转换、基元三角化、插件工厂分发、固定与挂载 OpenGL 相机、持久 tensor 输出、主机转换与同步审计，以及官方 `unisim.assert_batch_renderer_conformance` device-only 生命周期检查。没有 CUDA 设备的机器会跳过 CUDA 测试；macOS 上会运行 Metal 集成测试。

欢迎通过 [GitHub Issues](https://github.com/unilabsim/uniraster/issues) 提交问题、缺陷报告或新的后端与适配器贡献。

## 🔗 与 SpatialRT 的关系与引用

UniRaster 派生自 [SpatialRT](https://github.com/xkqin/SpatialRT)，包括其中的 SplitSpace 算子、Scene Capsule 实现、CUDA/Metal 原生源码及相关工具。本仓库明确不继承 SpatialRT 的 Git 历史；源文件中的原始版权声明予以保留。

如果使用底层 SplitSpace 研究工作，请引用原 SpatialRT 论文：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ 许可

[Apache License 2.0](LICENSE)。SpatialRT 原项目网站为 [spatialrt.com](https://spatialrt.com)。
