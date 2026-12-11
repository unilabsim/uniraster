# UniRaster

**面向 [UniSim](https://github.com/unilabsim/unisim) 的 SplitSpace 批量相机渲染插件 —— 提供 NVIDIA CUDA 与 Apple Metal 预编译包，无需任何图形管线。**

[PyPI](https://pypi.org/project/uniraster/) · [文档](docs/README.md) · [快速上手](docs/quickstart.md) · [安装指南](docs/installation.md) · [English](README.md)

[![PyPI 版本](https://img.shields.io/pypi/v/uniraster?color=blue)](https://pypi.org/project/uniraster/)
[![CI 状态](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml/badge.svg)](https://github.com/unilabsim/uniraster/actions/workflows/ci.yml)
[![Python 版本](https://img.shields.io/pypi/pyversions/uniraster)](https://pypi.org/project/uniraster/)
[![许可证：Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

UniRaster 实现了 UniSim 的 `BatchRenderer` 契约：输入单一标准视觉场景和批量刚体位姿，全程在设备端输出 `(num_envs, num_cameras, height, width, 4)` 的 FP16 RGB-D 张量。静态几何只需一次烘焙成共享的场景胶囊（Scene Capsule），动态机器人、物体与智能体则在纯 CUDA 或 Metal compute kernel 中完成光栅化合成——无需 Vulkan、OpenGL、EGL、显示服务或硬件 RT Core。

## 为什么选择 UniRaster

| 对比维度 | 传统 RTX / 图形管线相机 | UniRaster |
| :--- | :--- | :--- |
| **图形栈依赖** | 需要 Vulkan / OpenGL / EGL 上下文与 RT Core | 无——纯 CUDA C++ 或 Metal compute |
| **数据中心 GPU** | 依赖带光追单元或虚拟化图形能力的显卡 | 原生支持 A100、A800、H100、H800、L40S |
| **场景共享方式** | 每个环境复制一份场景 | 全部环境共享同一个只读 Scene Capsule |
| **PyPI 安装成本** | 需配置系统图形驱动与 SDK | 提供 Linux CUDA 与 macOS universal2 预编译 wheel |
| **仿真器边界** | 依赖仿真器私有 model / data 对象 | 仅消费解耦的 UniSim `RenderSceneDescription` |

## 支持平台与预编译 Wheel

| 平台 | 后端 | PyPI Wheel | 运行要求 |
| :--- | :--- | :--- | :--- |
| Linux `x86_64` | CUDA（`sm_80`–`sm_120` + PTX） | `py3-none-manylinux_2_28_x86_64` | NVIDIA 驱动 + CUDA 版 PyTorch，**无需 `nvcc`** |
| macOS（Apple Silicon 与 Intel） | Metal | `py3-none-macosx_11_0_universal2` | macOS 11.0+，着色器在运行时经 Metal 编译 |
| 其他平台（如 Windows、ARM Linux） | CUDA / Metal JIT | `py3-none-any` + sdist | 首次启动 GPU 时自动编译包内原生源码 |

## 安装

需要 Python `3.11+`：

```bash
uv pip install uniraster
```

验证安装并运行快速 GPU 基准测试（macOS 上传入 `--device metal`）：

```bash
uniraster info
uniraster smoke-test --num-envs 1024
```

## 快速上手

UniSim 后端提供视觉场景与相机描述。绑定相机时一次性烘焙共享 Scene Capsule，后续渲染循环完全留在 GPU 上。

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

renderer.materialize(scene)                   # 冷路径
renderer.bind_pose_layout(scene.body_names)  # 冷路径
renderer.bind_cameras(cameras)                # 冷路径：烘焙 Scene Capsule
renderer.update_pose_tensor(
    PoseTensorView(scene.body_names, body_pos_w, body_quat_w)
)
result = renderer.render_tensor(env_origins=env_origins)
rgbd = result.rgbd  # [64, 1, 128, 128, 4]，CUDA 上的 FP16
```

- **通道定义：** RGB 取值范围为 `[0, 1]`；第 4 个通道是以米为单位的 metric z-depth。
- **缓冲区所有权：** 相同行数的下一次调用会复用 `result.rgbd`；如需跨调用保留画面，请自行复制。
- **热路径约束：** 位姿、环境原点、行选择与输出始终驻留 GPU；明确不支持 NumPy 位姿更新和 host 回读。
- **直接入口：** 如果所用 UniSim 版本的 `BATCH_RENDERER_SPECS` 尚未列出 `uniraster`，可用相同参数直接调用 `uniraster.create_batch_renderer(...)`。

## 架构速览

1. **冷路径烘焙** —— `bind_cameras` 对静态场景几何三角化，并烘焙只读 Scene Capsule（球面 RGB + 米制径向深度探针）。
2. **设备端位姿同步** —— `update_pose_tensor` 直接别名调用方持有的 `(pos_w, quat_w)` 张量，零主机拷贝。
3. **融合 SplitSpace 渲染** —— CUDA / Metal kernel 将动态关节连杆与胶囊背景做精确 1/z 深度测试合成，并支持多智能体三维互遮挡。

## 当前边界

UniRaster 遵循 UniSim 的单一 canonical 场景契约，不支持的能力会明确报错：

- 不支持逐环境场景 variant、视觉 domain randomization、透明度和相机自遮挡过滤。
- 同一次绑定的所有相机必须使用相同的垂直 FOV。
- UniSim 适配层目前仅面向 CUDA，不声明 CUDA Graph capture。
- 静态背景采用光场近似，动态几何通过光栅化与深度测试合成到背景上。
- Tensor `env_ids` 会先渲染完整批次再选取行；重复或越界 ID 在 GPU 上校验，并在 `close()` 冷路径边界报告。

## 文档与示例

| 文档 | 内容 |
| :--- | :--- |
| [安装指南](docs/installation.md) | 硬件矩阵、CMake AOT 预编译、环境变量与故障排查 |
| [快速上手](docs/quickstart.md) | 端到端 UniSim 集成流程 |
| [仿真器适配](docs/adapters.md) | 仿真器适配器与独立传感器 |
| [场景胶囊](docs/scene_capsules.md) | Capsule 格式、烘焙与采样 |
| [SpatialWorld-Bench](docs/spatialworld_bench.md) | 基准测试协议 |
| [架构设计](docs/architecture.md) | SplitSpace kernel 与显存布局 |
| [示例](scripts/examples/README.md) | 可运行脚本及 MuJoCo / Metal 演示 |
| [发布流程](docs/releasing.md) | 标签驱动 CI、预编译 wheel 流水线与 PyPI Trusted Publishing |

## 开发

克隆时请带上固定版本的 UniSim 契约子模块：

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

若克隆时未带子模块，请先运行 `git submodule update --init --recursive`。

```bash
uv run --frozen pytest
uv run --frozen ruff check .
uv build
uv run --frozen twine check dist/*
```

测试覆盖场景转换、基元三角化、工厂分发、固定与挂载相机、持久张量输出、主机传输审计及 `unisim.assert_batch_renderer_conformance`。无 CUDA 设备的机器会跳过 CUDA 测试；macOS 上会运行 Metal 集成测试。欢迎通过 [GitHub Issues](https://github.com/unilabsim/uniraster/issues) 反馈问题或贡献新适配器。

## 致谢与引用

UniRaster 的 SplitSpace 算子、Scene Capsule 格式与原生 CUDA/Metal kernel 派生自 [SpatialRT](https://github.com/xkqin/SpatialRT)（[spatialrt.com](https://spatialrt.com)），并针对 UniSim `BatchRenderer` 插件契约进行了重构；源文件中保留了原始 Apache-2.0 版权声明。

若使用底层 SplitSpace 研究工作，请引用 SpatialRT 原论文：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## 许可证

[Apache License 2.0](LICENSE)
