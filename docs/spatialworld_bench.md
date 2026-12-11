# SpatialWorld, WorldMutator & SpatialWorld-Bench

Alongside the pure-CUDA `SplitSpace` runtime engine, UniRaster introduces a standardized protocol for **intervenable embodied evaluation**: testing whether embodied policies genuinely perceive and adapt to physical 3D world changes rather than memorizing static trajectories.

---

## 1. SpatialWorld Asset Hierarchy

**SpatialWorld** organizes continuous metric indoor-to-outdoor environments under a unified coordinate frame:
- **17,288** physics-ready furnished building interiors connected seamlessly to arterial city blocks and aerial urban canyons;
- **2.07M** interactive rigid and articulated objects (`doors`, `drawers`, `chairs`, `tables`, `YCB manipulation items`, `street barricades`) with watertight collision hulls and PBR materials;
- Exported as lightweight **Scene Capsules** (`6–95 MiB` per local zone) for non-RTX GPU cluster training.

---

## 2. `WorldMutator`: Counterfactual Spatial Intervention & Deterministic Rollback

`uniraster.WorldMutator` exposes a 4-primitive runtime intervention API with sub-millisecond pure-GPU capsule registry updates:

```python
from uniraster import DynamicMeshRegistry, WorldMutator

mutator = WorldMutator()

# 1. Spawn physical obstacles along a previously memorized corridor or flight path
mutator.spawn_obstacle(kind="road_barrier", pos_m=(2.4, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0))
mutator.spawn_obstacle(kind="crate", pos_m=(1.8, -0.6, 0.0))

# 2. Mutate door connectivity or furniture layout
mutator.set_door_state("building_04/door_main", mode="closed")
mutator.mutate_furniture("building_04", "building_04/Layout_Desk/2", pose={"p": [1.2, 0.5, 0.0]})

# 3. Compile spawned counterfactual geometry directly into DynamicMeshRegistry for SplitSpace CUDA rendering
dyn_reg = DynamicMeshRegistry()
obstacle_poses = mutator.register_into_dynamic_meshes(dyn_reg)

# 4. Deterministic rollback to canonical pre-episode world state (zero residual drift across 1,000 cycles)
mutator.rollback()
```

---

## 3. `SpatialWorld-Bench` Evaluation Protocol (3,600 Zero-Leakage Episodes across 5 Tracks)

`SpatialWorld-Bench` defines **3,600 canonical bilingual episodes** partitioned across a strict four-way zero-leakage city split (`Train 2,160` / `Val-Seen 440` / `Val-Unseen-Layout 480` / `Test-Unseen-District 520`) over **five multi-embodiment tracks**:
1. **T1: Indoor R2R & Two-Story Stairs (900 episodes)** — multi-floor room-to-room vision-language navigation across 15 commercial building categories;
2. **T2: Continuous Street-to-Interior Locomotion & Grasping (800 episodes)** — cross-threshold automatic-door traversal and frictional object manipulation (`Unitree Go2`, `Unitree G1`, `9-DoF Panda`, `12-DoF TidyBot+Panda`);
3. **T3: Street Signage Navigation & Topological Detour (600 episodes)** — urban street VLN guided by storefront signage;
4. **T4: 3D Aerial Facade VLN & Turbulent Gust Hover (500 episodes)** — 6-DoF quadrotor navigation under wind gusts and official `25.0 m` / strict `5.0 m` stopping protocols;
5. **T5: Air–Ground Counterfactual Multi-Agent Search (800 episodes)** — collaborative aerial-scout and ground-robot target localization.

For counterfactual robustness audits, any canonical episode can be paired on-the-fly with a `WorldMutator` intervention twin `(Nominal, Mutated)` (e.g., locked shortcut doors, corridor roadblocks, or relocated tabletop items) with deterministic sub-100 ms rollback.

### Primary Metrics
- **Nominal SR / SPL**: Success Rate and Success weighted by Path Length in the unmodified scene.
- **Post-Mutation SR / SPL ($\text{SR}_{\text{mut}}$)**: Success Rate when `WorldMutator` injects a physical obstruction or topological change along the nominal trajectory after `rollback()`.
