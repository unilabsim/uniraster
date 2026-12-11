# Examples

Run them from the repository root after `uv sync`.

| Script | What it shows |
| :--- | :--- |
| [`quickstart.py`](quickstart.py) | Bake a demo capsule, render RGB-D, query the 3D-ESDF, sweep throughput from 64 to 4,096 worlds. No assets needed. |
| [`simulators/mujoco_visual_rl.py`](simulators/mujoco_visual_rl.py) | Batched visual RL on MuJoCo, no OpenGL or EGL context. Uses the demo-only bridge in [`mujoco_demo.py`](mujoco_demo.py). Needs `uv sync --extra mujoco`. |

```bash
uv run python -m scripts.examples.quickstart
uv run python -m scripts.examples.simulators.mujoco_visual_rl
```

Benchmarks live in [`scripts/benchmarks/`](../benchmarks).
