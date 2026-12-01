# AssemblyBench · Assemble the fragmented object (standard)

## Task

Use both dexterous hands to reassemble the object on the table. Infer fragment
poses and mating surfaces from the cameras. The robot acts through its joint
actuators. Valid mating surfaces can bond automatically when brought together.
When you finish, let the assembly settle and end the episode with `finish`.

## Robot interface

Read `GET /spec` or the MCP tool `spec` for the robot, action layouts and limits,
available cameras, proprioception groups, and kinematics frames. The service
returns camera images and robot measurements. Assembly progress is private.

### Python client

```python
from assemblybench.standard.client import Robot

r = Robot("http://127.0.0.1:8000")
spec = r.spec()
o = r.get_obs(cameras=["table", "left_wrist_camera"], depth=True)
rgb = o.last["table"]
z_m = o.last_depth["table"]
q = o.group("joint_pos", now=True)
target = o.group("joint_target", now=True)
r.submit("joint_position", [target], dt=0.04, interpolate="linear", video="none")
r.hold(0.10, cameras=[], video="none")
fk = r.fk(q, links=spec["kinematics"]["tcp_frames"])
ik = r.ik(fk["poses"], seed=q)
r.status()
# Start a fresh development episode with POST /reset before finishing.
r.finish()
```

The original EFE `from rcb_client import Robot` client works with the same URL.
`get_obs` and kinematics read the paused state. `submit` executes each chunk
before returning, and `hold` advances physics with the current targets. A
development reset uses the original scene seed and returns the new episode’s
first observation.

### MCP tools

Use `spec`, `observe`, `submit`, `kinematics`, `reset`, and `finish` on
`efe-robot`. The tools share the HTTP episode and return the same robot data.
Image, array, and video files are written under the configured workspace’s
`obs/` directory. `submit` accepts `actions` or a workspace-relative
`actions_file` (`.npy`, `.csv` or `.json`). Send a hold via
`submit(type="joint_position", interpolate="hold", seconds=0.10)` with no rows.
Pass FK or IK request fields in `kinematics(body={...})`. When a long MCP call
returns `pending`, use `observe(operation=...)` to retrieve its result.

### Actions and cameras

- `joint_position` uses left arm, right arm, left fingers, right fingers.
  Sharpa Wave has 58 columns. The layout and joint limits come from the
  running model. Targets are absolute radians.
- `ee_pose` uses left wrist pose, left fingers, right wrist pose, right
  fingers. Each wrist pose is the world-frame flange `[x,y,z,qw,qx,qy,qz]`
  in metres with a `wxyz` quaternion. Finger targets are absolute radians.
  Both wrist poses and sets of fingers belong in every row.
- Send one or more rows with `dt` from 0.02 to 0.50 s in multiples of 0.02 s.
  A chunk covers at most 10 s. `hold` applies each row immediately.
  `linear` interpolates from the preceding command. For wrist poses the
  position is linear and orientation uses shortest-path SLERP.
- Wrist IK generates joint targets for the physical position servos. It
  checks kinematic reachability and joint limits. Check the per-row `plan`
  result after a Cartesian action. Collision-aware planning is outside
  this interface. If a row fails IK, execution stops before that row.
- Set `depth="last"` or `depth="frames"` for metric camera z-depth.
  `last_s` reads recent RGB history. Use `video="frames"`, `"mp4"`,
  `"both"`, or `"none"`. Each returned frame has a control step and a
  simulated timestamp, with calibration in `extrinsic_cv` and camera metadata.
  Wrist extrinsics move with the robot. Choose `cameras=[]` for proprioception only.
