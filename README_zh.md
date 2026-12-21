# UniRaster

**面向 [UniSim](https://github.com/unilabsim/unisim) 的 SplitSpace 批量相机渲染插件 —— 支持 CUDA、ROCm 与 Metal，无需图形管线。**

[PyPI](https://pypi.org/project/uniraster/) · [文档](docs/README.md) · [快速上手](docs/quickstart.md) · [安装指南](docs/installation.md) · [English](README.md)

[![PyPI 版本](https://img.shields.io/pypi/v/uniraster?color=blue)](https://pypi.org/project/uniraster/)
[![CI 状态](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg)](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml)
[![Python 版本](https://img.shields.io/pypi/pyversions/uniraster)](https://pypi.org/project/uniraster/)
[![许可证：MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

## 💡 概述

UniRaster 实现了 UniSim 的 `BatchRenderer` 契约：从单一标准视觉场景和批量刚体位姿出发，全程在 GPU 上输出多环境、多相机的 FP16 RGB-D 张量。静态几何一次烘焙成共享的场景胶囊（Scene Capsule），动态机器人、物体与智能体由 CUDA、HIP 或 Metal kernel 合成——无需 Vulkan、OpenGL、EGL 或硬件 RT Core。

## ✨ 亮点

- 🚀 **轻松安装** —— Python `3.11+` 下 `pip install uniraster` 即可使用，提供 Linux CUDA（`sm_80`–`sm_120`）与 macOS Metal 预编译包。
- 🖥️ **多平台支持** —— 覆盖 Linux 下的 NVIDIA 与 [AMD ROCm](docs/installation.md#amd-rocm-on-linux) 显卡、macOS 下的 Apple Silicon Mac，并为其他平台提供自动源码编译回退。
- ⚙️ **零图形管线** —— 原生支持数据中心卡（A100、H100、L40S）与 RTX 显卡，无需图形驱动或显示服务。
- 🌍 **一个场景，所有世界共用** —— 全部环境共享同一个只读 Scene Capsule。
- ⚡ **纯设备端热路径** —— 在调用方 stream 上输出持久化 `(num_envs, num_cameras, H, W, 4)` FP16 RGB-D，无主机回读。
- 🤖 **灵活场景** —— 支持平面、球体、立方体、圆柱、胶囊体、椭球与三角网格，支持固定/挂载相机与多智能体互遮挡。
- **可选 OptiX 后端** —— 在 Python 3.12+ 上通过 `warp-optix` 输出光线追踪 RGB-D，与 SplitSpace 共用后端无关的场景、位姿、相机和输出契约。

## 📦 安装

```bash
uv pip install uniraster

uniraster info
uniraster smoke-test --num-envs 1024   # macOS 可加 --device metal
```

## 🚀 快速上手

用 `PerceptionStack`（感知契约的参考消费者）把渲染器绑定到 UniSim backend 的 body-pose plane。
下面这几行代码同样适用于 MuJoCo、MJWarp 以及任何声明了 render 投影的 backend。

```python
import uniraster
import unisim
from unisim.perception import PerceptionStack

backend = unisim.create_backend("mjwarp", scene, num_envs=64, body_state_required=True)
unisim.require_perception_support(  # 缺少能力时 fail closed，并指明缺的是什么
    backend.get_perception_capabilities(), "body_pose", "render_scene"
)

# 冷路径：stack 投影视觉场景，通过工厂构建渲染器，并把渲染器绑定到 backend 的 body-pose plane。
stack = PerceptionStack(
    backend,
    renderer=lambda scene: unisim.create_batch_renderer(
        "uniraster", num_envs=64, num_cameras=1, width=128, height=128, device="cuda:0"
    ),
    device="cuda:0",
)
(camera,) = backend.get_render_cameras(("front",), width=128, height=128)
stack.renderer.bind_cameras((camera,))  # 烘焙共享 Scene Capsule

# 热路径：一次 pose-plane 读取供给所有已绑定的插件，在调用方的 stream 上执行。
stack.publish()
result = stack.renderer.render_tensor()
rgbd = result.rgbd  # [64, 1, 128, 128, 4]：RGB 位于 [0, 1]，第 4 通道为 z-depth（米）
```

相同行数的下一次调用会复用 `result.rgbd`，需要跨调用保留画面时请自行复制。完整示例见
[`scripts/examples/unisim_mjwarp_render_smoke.py`](scripts/examples/unisim_mjwarp_render_smoke.py)。
`unisim.create_batch_renderer("uniraster", ...)` 会分发到同一个渲染器；`uniraster.UNISIM_PERCEPTION_CONTRACT_VERSION`
是本包构建时所依据的 UniSim 感知契约版本。自带位姿的调用方仍可使用更底层的生命周期
`materialize` → `bind_pose_layout` → `update_pose_tensor` → `render_tensor`；固定相机属于其环境坐标系，
并跟随 `env_origins`。本次 co-design 对本仓库的影响评估见 [docs/perception-codesign.md](docs/perception-codesign.md)。

OptiX 后端需要在 Python 3.12+ 和兼容的 NVIDIA OptiX 驱动环境下安装 `uniraster[optix]`，并在同一工厂函数中传入 `backend="optix"`。它支持相同的几何与 Tensor 生命周期，不 import 或访问仿真器私有 model/data；目前不支持透明度、相机过滤或 CUDA Graph，且有界几何必须留在各自环境单元内。

![SpatialRT 与 OptiX 的 RGB-D 对比](docs/images/optix-splitspace-rgbd.png)

## 🛠️ 开发

```bash
git clone https://github.com/unilabsim/uniraster.git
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

UniRaster 的 SplitSpace 算子与原生 CUDA/HIP/Metal kernel 派生自 [SpatialRT](https://github.com/xkqin/SpatialRT)（[spatialrt.com](https://spatialrt.com)），并适配到 UniSim `BatchRenderer` 契约。若使用底层 SplitSpace 研究工作，请引用：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ 许可证

[MITNC-1.0](LICENSE)（MIT + NO CLAUDE）
