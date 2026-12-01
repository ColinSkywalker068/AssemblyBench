# Physical fingertip manipulation

A trusted action replay uses the original 30.2 g shard from released Breaking Bad mug
`b88bcf33f25c6cb15b4f129f868dedb/fractured_65`, fragment 1, at seeded layout 9. It
uses the stock Marvin–Sharpa actuators, finite tabletop, and mesh-derived SDF
collider. This diagnostic retains the previous non-target anchor fixture to
reproduce the reset. The manipulated shard is a free body throughout. Assembly
attachment is disabled and the replay checks that no body or joint forces and
no equalities are active.

The grasp was found by sampling nearly antipodal points on the original
triangles, screening candidate wrist and finger postures with scratch IK and
native MuJoCo contacts, then executing 50 Hz joint-position targets. A
temporary target adjustment compensated normal pose tracking error using
geometry from the trusted diagnostic process. Stock position servos remained
in the loop.

The regression measures sustained airborne clearance from the original
vertices, fingertip loading on both sides of the gripper, displacement relative to
the wrist, geodesic rotation during the rotate phase, and contact-free withdrawal
to tabletop support. A transfer requires uninterrupted aerial hold by the receiver
from bilateral contact through release by the giver.

The verified 526-action trace reached a peak clearance of 72.32 mm between the
original mesh and tabletop. Opposing contacts carried the shard continuously
for 3.32 s without table support. The wrist-relative position span during the
hold was 0.744 mm, the measured rotation was 0.429 rad, and the released shard
held on the tabletop for 1.58 s. Its deepest native contact during the trace
was 0.839 mm. With rendering disabled, 10.52 s of simulation took 27.41 s of
wall time on Maxwell. Recording the same run took 215.66 s at 960 × 720 and
25 video frames per second. Both runs returned identical manipulation scores.
Replaying this trace in the released benchmark with every fragment dynamic
and assembly attachment enabled still passed grasp, lift, rotation and
release. The peak clearance was 72.27 mm and no attachment activated.
[Free-anchor replay](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/benchmark_free_anchor_replay.json)

The right hand also transported the suspended shard about 146 mm into the joint
workspace. Five left-hand receiver postures passed native collision and
IK screening with the giver present. Early transfer attempts established
airborne contact from both hands. The single-pad catch gave at most 0.16 s of
left-only airborne contact and ended with 4.28 N of table support. A targeted
index correction reached simultaneous left thumb and index loads of 0.160
and 0.075 N per contact. During donor opening the shard continued to load
the donor and lost left index contact.
[Receiver trials](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/handover_screened_rollouts.log) ·
[Single-pad attempt](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/handover_attempt_4.json) ·
[Index feedback trial](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation/handover_index_feedback.log)

## Verified handover

Preloading the receiver and separating the measured donor contact patches
enabled a deliberate right-to-left handover of the same shard. The 901-action
trace replayed from standard reset in the released benchmark with all parts
dynamic and attachment enabled. All joint and body external forces and all
equalities stayed inactive. The left thumb and index physically retained the
fragment through right wrist withdrawal and the final hold.

- Stable receiver-only support lasted **0.96 s**. The table clearance
  stayed above **117.18 mm** with no meaningful load from the donor,
  tabletop, other fragments, or any other geometry.
- The donor wrist moved another **28.72 mm** after the last overlap between
  both hands. The fragment's left-wrist-relative drift in the measured
  interval stayed within **2.83 mm** and **0.099 rad**.
- The receiver exerted **0.29738 N** mean upward force against
  **0.29657 N** specimen weight. The fixed-anchor diagnostic also passed
  with a 0.92 s receiver-only hold.

[Benchmark receipt](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/benchmark_free_final.json) ·
[Fixed-anchor receipt](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/validation_fixed_final.json) ·
[Action trace](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/handover_verified_targets.npz) ·
[Transfer video](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/handover_with_retreat.mp4)

```bash
cd /local_data/yz11445/projects/AssemblyBench
workspace=/local_data/yz11445
evidence="$workspace/experiments/AssemblyBench/embodied_followup/handover"
bundle="$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65"
OPENBLAS_NUM_THREADS=1 "$workspace/envs/assemblybench/bin/python" \
  "$evidence/verify_handover.py" "$bundle" "$evidence/handover_verified_targets.npz" \
  "$evidence/replayed_handover.json" --benchmark
```

## Replay

```bash
cd /local_data/yz11445/projects/AssemblyBench
workspace=/local_data/yz11445
data="$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65"
run="$workspace/experiments/AssemblyBench/reversible/manipulation"
MUJOCO_GL=osmesa OPENBLAS_NUM_THREADS=1 "$workspace/envs/assemblybench/bin/python" \
  -m assemblybench.validation.manipulation "$data" "$run/grasp_lift_rotate_release.npz" \
  --output "$run/replay.json" --video "$run/replay.mp4"
```

The archived trace and video are in the [Maxwell manipulation output](/local_data/yz11445/experiments/AssemblyBench/reversible/manipulation).
This is a demonstrated trajectory on a particular released shard and seed.
It does not establish general grasp success or assembly feasibility on other
fragments.
