# AssemblyBench

AssemblyBench runs official Breaking Bad release patterns in MuJoCo with the
DexHandExam Tianji Marvin dual-arm rig and two Sharpa Wave hands. Each episode
uses a seeded tabletop layout of the released fragments.

All fragments are dynamic rigid bodies with native mesh-derived signed-distance
collisions. One reference fragment establishes the target frame. Both hands
apply physical contacts and friction. Private mating gates activate reversible
body welds at the pose the fragments actually achieve.
[Mechanism and validation](docs/reversible.md)

## Setup

For a fresh clone on Windows, follow the [WSL 2 deployment guide](docs/wsl-deployment.md).
It covers the three mug samples, Docker and Harbor, and both subscription launchers.

Maxwell's working environment is
`/local_data/yz11445/envs/assemblybench/bin/python`. It uses Python 3.12 and
MuJoCo **3.17.0**. Install in your own workspace with these commands.

```bash
cd /local_data/yz11445/projects/AssemblyBench
workspace=/local_data/yz11445
export PIP_CACHE_DIR="$workspace/cache/pip"
python3.12 -m venv "$workspace/envs/assemblybench"
bench_python="$workspace/envs/assemblybench/bin/python"
"$bench_python" -m pip install -c constraints.txt -e '.[test]'
```

Robot data is installed once, outside the source repository. EFE's Tianji mesh
conversion requires its original MuJoCo **3.4.0** build environment. The prepared
assets on Maxwell are already available at
`/local_data/yz11445/tools/assemblybench/efe-assets`. To reproduce them elsewhere
or to install Wuji Hand 2.2, use the separate builder.

```bash
python3.12 -m venv "$workspace/envs/assemblybench-efe"
builder="$workspace/envs/assemblybench-efe/bin/python"
"$builder" -m pip install -r assemblybench/_efe/requirements-assets.txt
"$builder" -m assemblybench.robot_assets "$workspace/tools/assemblybench/efe-assets" \
    --build-dir "$workspace/cache/assemblybench/tianji-build" --wuji
```

The asset installer verifies the pinned files against EFE's manifests. Set
`ASSEMBLYBENCH_ROBOT_ASSETS` or provide `--robot-assets` for a different location.
On Maxwell headless rendering uses the system OSMesa library and runs on the CPU.
The interactive viewer requires a desktop display and the GLFW/OpenGL backend.

## Import and run

Import a fracture directly from the official compressed release. The conversion
preserves the released fragment labels and relative geometry.

```bash
archive="$workspace/datasets/raw/breaking_bad/official_release_v4/everyday_compressed.zip"
bundle="$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65_filtered"

# Create this bundle if it does not already exist.
"$bench_python" -m assemblybench.cli convert "$archive" "$bundle" \
    --prefix everyday_compressed/Mug/b88bcf33f25c6cb15b4f129f868dedb/fractured_65

# Choose a fresh output directory.
MUJOCO_GL=osmesa OPENBLAS_NUM_THREADS=1 "$bench_python" -m assemblybench.cli run "$bundle" \
    --seed 7 --steps 80 --capture --quality-samples 256 \
    --output "$workspace/experiments/AssemblyBench/my_mug_run"

MUJOCO_GL=glfw "$bench_python" -m assemblybench.cli view "$bundle" --debug-contacts
```

A run saves `scene.xml` with an `episode_start` keyframe, the executed action
array, a configuration and result receipt, and optional RGB, metric depth and
calibration files. The scene XML refers to the robot asset and bundle files at
their installed locations. To reconstruct the evaluated episode, rerun with the
same seed, initial-state mode and configuration. Use `--actions` to replay an
absolute target trace in NPY or JSON. Without a trace, the command runs a
synchronized wrist and finger motion check.

Choose seeded placement with `--arrangement scattered` or `organized`.
Conversion omits pieces strictly below 2.5% of the intact object's volume.
Use `--min-volume-fraction 0` to keep all released pieces. Reimport older
bundles to record a volume-filter receipt.
At reset, each fragment starts 12 mm above the tabletop with a small seeded
tilt and settles under gravity. The reset gate requires 2 s of sustained
tabletop support and low pose drift, with each piece's average upward
table force within 20% of its weight. It retries unsettled layouts
deterministically and records the accepted seed and settling time. Exported scene XML
and diagnostic receipts are trusted evaluator artifacts.
[Asset format and coordinate conventions](docs/assets.md)

## Agent interface

External agents can use EFE's `eai-standard/3.0` HTTP client or its MCP tools
to interact with one paused simulator episode. [Standard service guide](docs/standard.md)

The first evaluation task uses Harbor and a read-only export of the mug's
geometry. [Evaluation setup and validation](docs/first-trial.md)

For live model control, use the [Astra subscription launcher](docs/astra.md).

```python
from assemblybench.control import WristTarget
from assemblybench.environment import Environment, EnvironmentConfig

bundle = "/path/to/portable_bundle"
config = EnvironmentConfig(seed=7, images=True)
with Environment(bundle, config=config) as env:
    obs, info = env.reset()
    action = obs["joint_position"].copy()
    obs, reward, terminated, truncated, info = env.step(action)

    left = obs["wrist_pose"]["left"]
    obs, reward, terminated, truncated, info = env.step_cartesian(
        wrists={"left": WristTarget(left[:3] + [0.01, 0, 0], left[3:])},
        fingers={"right": action[env.action_layout["fingers"]["right"]]},
    )
```

- **Actions.** A flat array in absolute radians, ordered left arm J1–J7,
  right arm J1–J7, left fingers, right fingers. Sharpa has 58 columns and
  Wuji has 54. Use `action_names` and `action_bounds` to discover the
  compiled ordering and limits. Finite targets are clipped to actuator
  limits. Every target is applied together over ten 2 ms physics substeps.
- **Wrist IK.** World-space XYZ in metres with optional world-relative WXYZ
  quaternion. The site is the hand flange. Fingers use independent absolute
  targets. Omitted groups retain their last command. Endpoint IK solves on
  scratch data with joint limits. It can return an infeasible result, and
  `step_cartesian` requires convergence by default. Collision-aware planning
  and safe trajectory generation are policy responsibilities.
- **Observations.** Joint positions, velocities and actuator efforts are in
  action order. Wrist poses are XYZ followed by WXYZ. Four cameras provide a
  global view, a tabletop view and two moving wrist views. RGB is uint8.
  Depth is optical-axis Z in metres. Intrinsics use pixel centres indexed
  from zero. Extrinsics map between world coordinates and camera
  right/down/forward axes. Set `images=False` for state-only operation or
  `env.render(camera)` for one view.
- **Scoring.** Geometric success checks each fragment within 4 mm and 0.08 rad
  of its global anchor-relative target. Physical success checks low body
  speeds, limited penetration and a connected weld forest with bounded
  strain. Both must persist for 0.5 seconds, sampled at physics substeps
  in attachment-enabled episodes. Reward is one on success. Use
  `AssemblyCriteria(require_release=True)` or `--require-release` to require
  the completed assembly to persist without robot contact.
- **Evaluation boundary.** `privileged=True` adds fragment poses, GT targets
  and separate scoring results. A trusted runner owns the simulator,
  bundle, weld settings, events, and detachment authority. Send policies
  only their observations, action interface, and overall outcome. The
  local developer API exposes MuJoCo model and data and must remain in the
  trusted process.
- **Detachment.** A trusted operator can call `env.detach(left_id, right_id)`.
  The released cut must separate before any pair across it can reattach,
  even if the cooldown expires. For operator trials that continue after
  reaching the goal, set `terminate_on_success=False`.

## Verification and limitations

[Upstream embodiment and deviations](docs/upstream.md) ·
[SDF search, measurements and limitations](docs/sdf.md) ·
[Implementation design](docs/implementation.md) ·
[Run receipts and screenshots](docs/verification.md)

The native SDF samples the original triangles in an adaptive octree. Thin walls
and sharply mating surfaces can exhibit submillimetre sign errors, some shallow
contacts can be missed, and the finite tabletop can support a fragment with
small penetration. Import requires valid closed solids and reports failures.
See the current [reversible assembly validation](docs/reversible.md) for
physical approach trials, manipulation rollouts, and unresolved behaviors.
