# Reversible assembly and physical verification

The later embodied trials and their receipts are recorded in
[Embodied follow-up trials](embodied_followup.md).

AssemblyBench infers each private mating pair from positive-area overlap of
opposed original triangles at the source assembly transforms. It retains
paired area-weighted surface witnesses in the fragment-local frames. This
filters out incident point and edge contacts. [Mating geometry and GT clearance](mating.md)

At each 2 ms physics substep the evaluator measures the relative SE(3) pose,
relative velocity at the partner's origin, surface coverage and penetration.
A sustained qualified pair between two distinct components activates a native
body weld. The weld stores the **achieved** body-to-body transform. Activation
does not write positions or velocities. Native collision remains enabled,
including within an attached component. This follows EFE's measured-pose
activation and adds pairwise surface checks, graph connectivity and
detachment. [EFE LACK mechanism](https://github.com/mll-lab-nu/embodied-first-exam/blob/main/images/ikea-mujoco/scenes/lack/lack_mechanism.py)

The active graph is a forest. Multiple valid interface edges between two
subassemblies give alternate connections, with at most one accepted when
joining those components. All fragments are dynamic in benchmark episodes,
including the reference fragment used in scoring. An archival diagnostic can
pin that fragment through the validation API, so its attached component stays
at the fixture. The operation
`env.detach(a, b)` opens an active edge. Every candidate spanning the cut
stays disarmed until its measured separation passes the rearm threshold and
the cooldown expires. Reset deactivates the welds and clears their achieved
poses, dwell timers, and detachment history.

The geometry check independently compares every body to its **global**
anchor-relative target. A chain of valid local welds with accumulated pose
error can fail geometry. The physical check requires a connected active
weld forest, low speeds and limited measured contact penetration and weld
strain. Both checks must persist over the terminal dwell. Geometry and
physical dwell receipts are available in privileged mode. Use
`require_release=True` to include release from robot contact. The historical
contact-only scoring path remains available with `attachment_enabled=False`
and samples terminal conditions at control boundaries.

The evaluator owns all asset and target files, compiled MJCF, interface
labels, diagnostic modes, and `detach` requests. Public observation packets
omit private geometry, predicates and attachment events. Code running in
the simulator process can inspect MuJoCo internals, so run evaluated policies
out of process with no access to the private bundle and forward only public
packets. The CLI publishes private receipts into the operator's chosen local
directory.

## Recommended starting settings

| Constraint | Default |
| --- | --- |
| Relative position and geodesic rotation | 2.5 mm, 0.06 rad |
| Patch gap and coverage | 1.2 mm, at least half the verified patch samples |
| Pair penetration limit | 1.5 mm measured across candidate components |
| Relative translational and angular speed | 25 mm/s, 0.20 rad/s |
| Attachment dwell | 80 ms of physics time |
| Detachment rearm | 250 ms cooldown plus at least 7 mm or 0.14 rad separation |
| Weld time constant and torque scale | 12 ms, 0.08 m |
| Global target error | 4 mm, 0.08 rad per fragment |
| Terminal weld strain | 2 mm, 0.05 rad per active edge |
| Terminal dwell | 0.5 s of physics time |
| Engine configuration | MuJoCo 3.17.0, implicitfast, 2 ms steps, 80 solver iterations, 80 SDF starts and 20 iterations |
| Contact friction | fragment 0.85, table 0.85, Wave finger pads 1.5, with respective torsional and rolling terms unchanged |

Tune in measured millimetres and radians using `AttachmentConfig` (Python)
or a trusted JSON override passed as `--attachment-config` (CLI). The patch
gate deliberately accepts sufficiently close verified surfaces when native SDF
search misses shallow contact. It can therefore engage across a submillimetre
gap. Thin surfaces and high speed remain sensitive to octree sampling and
discrete contact detection. [SDF limitations](sdf.md)

## Reproduce the verification

Run from the repository root with the pinned Python environment.

```bash
export OPENBLAS_NUM_THREADS=1
python -m pytest -q

MUJOCO_GL=osmesa python -m assemblybench.validation.weld_trial --video \
    --output /local_data/yz11445/experiments/AssemblyBench/reversible/new_weld_trial

workspace=/local_data/yz11445
run="$workspace/experiments/AssemblyBench/reversible/manipulation"
MUJOCO_GL=osmesa python -m assemblybench.validation.manipulation \
    "$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65" \
    "$run/grasp_lift_rotate_release.npz" --output "$run/replay_check.json"
```

The isolated calibration uses triangles from four closed synthetic test
SDF solids and force-controlled guides. It joins two independently bonded
subassemblies, translates the assembly by forcing only one fragment, detaches
and separates the cut, and reassembles it. A distinct run collides at a
near-aligned translation with a 90-degree rotation error and leaves every
weld inactive. Guide commands write only forces and torques after setup.

The archival validation replays two candidate direction witnesses from
Assembly Sim through MuJoCo force-and-torque approaches on the original
four-piece mug. The drop and collision stress cases use measured contacts
from the compiled geometry. The embodied rollout separately executes
position-servo commands against a released Breaking Bad mug fragment.
Synthetic fixtures and locally generated historical fractures are excluded
from benchmark episodes.

## Measured results

| Check | Result |
| --- | --- |
| Original mug, order 0 → 2 → 3 | Three bonds, both terminal checks pass for 0.500 s with fixture forces off. Worst fragment error 1.308 mm and 0.00933 rad. |
| Original mug, order 2 → 3 → 0 | Three bonds, both terminal checks pass for 0.500 s with fixture forces off. Worst fragment error 1.217 mm and 0.00728 rad. |
| Independent subassembly merge and reassembly | Both orderings pass. The four free fragments travel 117–126 mm when force is applied only to the first. Detachment stays open after cooldown in place, then reattaches after actual separation and seating. |
| Wrong orientation | A rotated fragment stays unbonded despite 24,400 native contact samples and 0.018 mm terminal translation error. Its angular error is 1.571 rad. |
| Robot-driven grasp | The real released mug shard stays airborne in an opposing thumb–index pinch for 3.32 s, with 72.3 mm maximum mesh/table clearance and 0.74 mm wrist-relative position span. |
| Robot-driven rotation and release | The same trace rotates the held part by 0.429 rad and releases it to stable tabletop support for 1.58 s. Maximum measured native penetration is 0.839 mm. |

The original mug tests use the historical fixed anchor and a force-and-torque
guide for preplanned approaches. The free calibration tests transport welded
subassemblies with force on one body. The grasp, lift, rotation and release
trace uses only stock position servos and simulated robot contacts. The
two force-guided results verify approaches and the bonding mechanism. Full
mug assembly by the arms remains unverified.

Replaying the same joint actions through the released-pattern benchmark
with every fragment free and automatic attachments enabled also passed
grasp, lift, rotation and release. Peak clearance was 72.27 mm and no
weld activated. [Default benchmark replay](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/benchmark_free_anchor_replay.json) ·
[Manipulation method and acceptance criteria](manipulation.md)

The handover trials reached simultaneous force-bearing contacts from both
hands, including an opposing thumb–index receiver grasp while the donor
still held the fragment. The receiver lost index contact during donor opening.
A separate single-pad catch had no more than 0.16 s of receiver-only airborne
contact and ended with table support. A controlled handover remains
unverified. An independent replay confirmed 0.16 s of left-only support
with peak mesh clearance of 60.7 mm and 19.6 mm of wrist-relative travel
along one axis during that interval. [Handover trials](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/handover_screened_rollouts.log) ·
[Single-pad support audit](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/handover_attempt_4_support_audit.json) ·
[Feedback trial](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/handover_index_feedback.log)

- [Original mug order 0 → 2 → 3 video](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/fixture_023/order-0-2-3.mp4) · [Terminal receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/scored_orders/order-0-2-3.json)
- [Original mug order 2 → 3 → 0 video](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/fixture_230/order-2-3-0.mp4) · [Terminal receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/scored_orders/order-2-3-0.json)
- [Transport, detach and reassemble video](/local_data/yz11445/experiments/AssemblyBench/reversible/weld_verified/order_a.mp4) · [Fixture receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/weld_verified/order_a.json)
- [Rejected rotation video](/local_data/yz11445/experiments/AssemblyBench/reversible/weld_verified/rejected_rotation.mp4) · [Rejection receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/weld_verified/rejected_rotation.json)
- [Sharpa manipulation video](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/grasp_lift_rotate_release.mp4) · [Native contact and motion trace](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/grasp_lift_rotate_release_no_render.json)

## Collision checks and wall time

At the exact historical mug target, all six true pairs produced native
contacts. Maximum penetration per pair was 5.7–93.3 μm, alongside
separately sampled source-triangle clearances. The robot stress screen found
arm–arm, hand–hand and within-robot contacts at sampled in-limit poses.
The parked home had zero contacts. The stress cases establish that the
collision categories are active. They do not certify collision-free motion.

No tested tabletop drop tunneled through the table in 44 trials from
0.15–5 m/s across the parameter sweep. The production baseline reached
4.04 mm transient penetration at 5 m/s. Lowest-vertex settled jitter at
2.5 and 5 m/s was at most about 3 μm RMS. A softer tabletop solref increased
high-speed penetration to 7.91 mm, supporting the existing .008 s setting.
Finite meshes, untested orientations, high velocities and thin surfaces
can still tunnel or exhibit noisy contacts.

| Mode | Control steps per wall second | Simulated time per wall second |
| --- | ---: | ---: |
| State only | 27.93 | 0.559× |
| One RGB view per step | 1.94 | 0.039× |
| Four RGB and depth views per step | 0.514 | 0.010× |

These are observed Maxwell timings from 40 control ticks per mode with
CPU OSMesa at 320×240 and two software rasterizer threads. Rendering cost
varies with configuration and load. The table compares one run and is not
a throughput guarantee.

[Physics validation and reproduction](physics_validation.md) ·
[Physics report](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/validation_v2/physics.json) ·
[Native SDF and fingertip contact overlay](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/validation_v2/native_fingertip_contact.png) ·
[Regression log](/local_data/yz11445/experiments/AssemblyBench/reversible/regression.log)
