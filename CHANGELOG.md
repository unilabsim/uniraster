# Changelog

## 0.1.1 - 2026-12-12

First release on the UniSim 2.10 batch-render contract, part of unilabsim/unisim#614.

- **Breaking:** require `unisim-core>=2.10.0`. The plugin imports the contract from `unisim.perception.batch_render` and `unisim.perception.descriptors` and uses only the tensor lifecycle (`bind_pose_layout`, `update_pose_tensor`, `render_tensor`). 0.1.0 declared `unisim-core>=2.9.4`, which has neither module.
- **Fixed:** a camera whose optical axis is exactly vertical rendered its image rotated about that axis by an angle unrelated to its roll (90 degrees for the identity frame). Overhead cameras now follow the OpenGL image orientation.
- **Added:** `scripts/examples/unisim_mjwarp_render_smoke.py` renders an MJWarp scene through UniSim's public API, checks the frames against the simulated poses, and measures throughput.

Create renderers with `uniraster.create_batch_renderer(...)`. `unisim.create_batch_renderer("uniraster", ...)` fails closed until UniSim marks the plugin `available`.
