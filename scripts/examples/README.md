# Examples

Run them from the repository root after `uv sync`.

| Script | What it shows |
| :--- | :--- |
| [`quickstart.py`](quickstart.py) | Bake a demo capsule, render RGB-D, query the 3D-ESDF, sweep throughput from 64 to 4,096 worlds. No assets needed. |
| [`simulators/mujoco_visual_rl.py`](simulators/mujoco_visual_rl.py) | Batched visual RL on MuJoCo, no OpenGL or EGL context. Uses the demo-only bridge in [`mujoco_demo.py`](mujoco_demo.py). Needs `uv sync --extra mujoco`. |
| [`unisim_mjwarp_render_smoke.py`](unisim_mjwarp_render_smoke.py) | The UniSim batch-render contract end to end: project an MJWarp scene and its cameras, bind tracked body poses, render RGB-D, check the frames against the simulated poses, and measure throughput. Needs the MJWarp runtime (see below). |
| [`visual_dr_showcase.py`](visual_dr_showcase.py) | Actual Metal/CUDA Visual DR matrices for camera, material, lighting, tabletop, photometric, and depth-sensor randomization. See [Visual DR](../../docs/visual_dr.md). Needs the `media` extra for PNG output. |

```bash
uv run python -m scripts.examples.quickstart
uv run python -m scripts.examples.simulators.mujoco_visual_rl
uv sync --extra mujoco
uv pip install "mujoco-warp~=4.1.0" "warp-lang>=1.15"   # MJWarp runtime for the smoke test
uv run python scripts/examples/unisim_mjwarp_render_smoke.py
```

Benchmarks live in [`scripts/benchmarks/`](../benchmarks).
