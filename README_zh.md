# UniRaster

[English](README.md)

UniRaster 是基于 SplitSpace 的批量相机渲染器，也是
[UniSim](https://github.com/unilabsim/unisim) `BatchRenderer` 契约的插件。它把一份
canonical 视觉场景和批量 body 位姿转换为多环境、多相机 RGB-D，不依赖 Vulkan、
OpenGL、EGL 或硬件 RT Core。

GitHub 仓库、PyPI 分发名、Python 包名、CLI 和 UniSim 插件 ID 统一为 `uniraster`。

## 功能

- 实现完整的 device-only UniSim 生命周期：场景物化、相机与位姿绑定、tensor 渲染、
  冷路径 rebuild，以及可重复调用的 close。
- 输出固定形状 `(num_envs, num_cameras, height, width, 4)` 的 RGB-D，结果是持久的
  CUDA FP16 view，不提供 host-readback 路径。
- 把静态几何烘焙成共享的 Scene Capsule，再通过 CUDA SplitSpace 算子合成动态
  body mesh。
- 支持平面、球、盒、圆柱、胶囊、椭球和三角 mesh，也支持一个 body 持有多个 geom。
- 支持固定相机和 body 挂载相机，只使用 OpenGL 坐标约定。
- 直接引用调用方持有的 `pos_w`、`quat_w` tensor，使用预分配位姿 scratch，在调用方
  当前 stream 上启动，并复用行选择输出 buffer。
- 保留来自 SpatialRT 的独立 CUDA/Metal sensor、capsule baker、ESDF 工具、示例和
  benchmark。当前 UniSim 插件面向 CUDA。

## 安装

```bash
uv pip install uniraster
```

Linux x86_64（CUDA `sm_80`–`sm_120`，无需安装 `nvcc`）和 macOS（Metal universal2
预编译包）可直接通过预编译 wheel 开箱即用；其他平台会在首次使用时自动为当前 GPU
编译包内原生源码。手动预编译方法和 Metal 支持见[安装文档](docs/installation.md)。

开发时请连同固定版本的 UniSim 契约子模块一起克隆：

```bash
git clone --recurse-submodules https://github.com/unilabsim/uniraster.git
cd uniraster
uv sync --frozen
```

如果克隆时没有带子模块，请先运行 `git submodule update --init --recursive`，再执行
`uv sync`。

## 快速上手

UniSim 后端提供独立的视觉场景和相机描述，渲染器不需要任何仿真器私有 model 或
data 对象。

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

RGB 通道位于 `[0, 1]`，最后一个通道是以米为单位的 z-depth。`result.rgbd` 由渲染器
持有，下一次相同行数的调用会复用它；需要跨调用保留图像时，消费方应自行复制。
明确不支持 NumPy 位姿更新和 host 图像读回；位姿、环境原点、行选择和输出在渲染热
路径中始终留在 GPU。

工厂形式要求所用 UniSim 版本的 `BATCH_RENDERER_SPECS` 已将 `uniraster` 标记为
available。本包始终提供直接入口：

```python
import uniraster

renderer = uniraster.create_batch_renderer(
    num_envs=64, num_cameras=1, width=128, height=128, device="cuda:0"
)
```

## 当前边界

UniRaster 遵循 UniSim 的单一 canonical 场景契约，不支持的能力会明确报错：

- 不支持逐环境场景 variant、视觉 domain randomization、透明度和相机自遮挡过滤。
- 同一次绑定的一组相机必须使用相同的垂直 FOV。
- UniSim 适配层目前只支持 CUDA，不声明 CUDA Graph capture。
- 静态背景采用光场近似，动态几何通过光栅化和深度测试合成到背景上。
- Tensor `env_ids` 行选择会先渲染完整批次再选取结果，小批次选择不会减少 kernel
  工作量。重复或越界 ID 在 GPU 上校验，并在 `close()` 冷路径边界报告。

## 开发与验证

```bash
uv sync --frozen
uv run --frozen pytest
uv run --frozen ruff check .
uv build
uv run --frozen twine check dist/*
```

测试覆盖场景转换、基元三角化、插件工厂分发、固定与挂载 OpenGL 相机、持久 tensor
输出、主机转换与同步审计，以及官方 `unisim.assert_batch_renderer_conformance`
device-only 生命周期检查。没有 CUDA
设备的机器会跳过 CUDA 测试。

发布流程和 PyPI Trusted Publishing 配置见 [docs/releasing.md](docs/releasing.md)。

## 与 SpatialRT 的关系

UniRaster 派生自 [SpatialRT](https://github.com/xkqin/SpatialRT)，包括其中的
SplitSpace 算子、Scene Capsule 实现、CUDA/Metal 原生源码及相关工具。本仓库是全新
仓库，明确不继承 SpatialRT 的 Git 历史；源文件中的原始版权声明予以保留。

原项目采用 **Apache License 2.0**。UniRaster 在 [LICENSE](LICENSE) 中保留同一许可。
SpatialRT 原项目网站为 [spatialrt.com](https://spatialrt.com)。

如果使用底层 SplitSpace 研究工作，请引用原 SpatialRT 论文：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## 许可

Apache License 2.0，详见 [LICENSE](LICENSE)。
