# AssemblyBench · Reassemble the fragmented mug (standard + geometry)

## Task

Use the two dexterous hands to reassemble the mug fragments on the worktop.
There is no prescribed assembly sequence. Genuine mating interfaces can attach
automatically once the physical fragments are brought into alignment and held
close and steady. The simulator bonds an eligible interface at the achieved
pose. A bonded subassembly remains dynamic.

## Goal

A successful final assembly has all fragments in the correct relative poses,
with physically stable bonds connecting the object. The assembled object must
be sufficiently still and free of excessive interpenetration through the
settling window. The verifier checks the complete assembly at the end. Partial
assemblies are recorded privately for analysis.

When you are done, call `finish` to end the episode. At the session cutoff, the
last episode is evaluated as it stands. Only that episode contributes to the
verdict. A drop or an incorrect approach can be recovered from during the
session. You receive robot observations and execution status throughout the
session. Scores and correctness feedback are private.

## Robot Interface

The fixed Tianji Marvin has two 7-joint arms and a 22-actuator Sharpa Wave hand
on each wrist. The service speaks `eai-standard/3.0`. Use either interface to
control the same episode.

### Client

```python
from rcb_client import Robot
r = Robot()
spec = r.spec()
obs = r.get_obs(cameras=["overview", "table", "left_wrist_camera", "right_wrist_camera"], depth=True)
q = obs.group("joint_pos", now=True)
r.fk(q, links=spec["kinematics"]["tcp_frames"])
r.status()
```

- Read `spec` for action column names and limits, camera calibration,
  proprioception groups, control timing, and kinematics frames.
- `get_obs` returns RGB, optional z-depth in metres, the camera transforms and
  robot sensor readings. `last_s` reads recent RGB history. A read advances no
  simulated time.
- `submit` executes a chunk. Use `joint_position` for both arms followed by both
  hands, or `ee_pose` for the left wrist and hand followed by the right wrist
  and hand. A wrist row uses world xyz in metres and a `wxyz` quaternion for the
  fixed mounting flange before the palm. Finger targets are absolute radians.
  The robot accepts hold or linear interpolation and row periods from 0.02 to
  0.50 s in multiples of 0.02 s. Cartesian targets use local joint-limited IK.
  The interface supplies no collision-aware motion planner.
- `hold(seconds)` advances physics with the current actuator targets. Between
  execution calls the simulator remains paused.
- `fk` and `ik` query robot-only kinematics without advancing physics. Consult
  `spec["kinematics"]` for named links, wrists and fingertips.

### MCP tools

The configured `efe-robot` server exposes `spec`, `observe`, `submit`,
`kinematics`, `reset`, and `finish`. It returns the same public metadata as the
client and writes RGB, depth, arrays and video under `/app/obs/`. `submit`
accepts rows inline or in an `actions_file` under `/app`. To hold the current
targets, send `type="joint_position", interpolate="hold", seconds=...` with no
rows. For a long call that returns `pending`, use `observe(operation=...)` to
retrieve its result. The Python client and MCP share the same state and reset
count.

### Static geometry

`/opt/geometry/graph.json` lists the fragments and their OBJ meshes, and the
genuine mate edges. The files are read-only. Mesh vertices are in metres in
the fragment-local coordinate frame. They describe the physical fragments in
the scene. The graph's edges describe target geometry, and the IDs identify
the mesh files. The graph supplies no current scene or camera-visible IDs.

Each edge is an ordered pair `left, right` and a 4 × 4 homogeneous matrix
`T_left_from_right`, stored by rows. With column coordinate vectors,
`p_left = T_left_from_right @ p_right`. Translation is in metres. The inverse
maps left-local coordinates into right-local coordinates. The graph has no
world pose. The robot's world frame is right-handed and Z-up. Camera
extrinsics use the documented OpenCV convention with right/down/forward axes.

Live object poses, segmentation or identity mappings, simulator state and
parameters, attachment status and predicates, verdicts, and reference
solutions are outside the available interface. Only robot actuator commands
affect the world. Use the provided geometry, robot observations and your own
code.

## Limits

- Time: 3,600 s from the start of the agent session, including computation,
  robot calls and waits.
- Tokens: model usage is recorded. The trial has no separate token cap.
- Network: EFE standard allowlist for model endpoints and package registries.
  Provider-side tools and general web search are disabled.
- Resources: 2 CPU cores, 10 GiB memory, 10 GiB storage, and no GPU for the agent.
- Reset: up to 20 resets during the session. Every reset restores the same
  frozen starting scene. Use MCP `reset` or `POST /reset`. A finished episode
  cannot be reset.
- Control: 50 Hz and a maximum of 10 simulated seconds per chunk. The first
  trial has no separate control-step cap.
- Work independently. Local code and algorithms are allowed. Use no human
  assistance, reference solutions, expert trajectories or previous agents'
  solutions. Save generated scripts under `/app/output/` for collection.
  End with `finish` when your work is complete.
