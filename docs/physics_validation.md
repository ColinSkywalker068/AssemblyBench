# Reversible assembly physics validation

The validation suite samples original triangle surfaces separately from the
native MuJoCo SDF contacts. It also measures impact stability and runs
control and camera timing on the full workcell.

## Historical mug approaches

The historical mug was assembled in two orders, `0 → 2 → 3` and
`2 → 3 → 0`, with fragment 1 fixed as the reference. Each trial started
with separated loose fragments. The fixture used the directional witnesses
from the earlier Assembly Sim audit as path proposals. It applied bounded
world forces and torques during staging and insertion, and stopped applying
them to each fragment after it joined the anchored component.

Both trials created three welds at about 0.555 mm global target offset
with 100% verified patch coverage. There were zero native patch contacts
at the attachment instant and zero native fragment penetrations over the
recorded runs. Attachment relied on the approved original-surface
proximity criterion. After the fixture turned off, the largest global
position and orientation errors across both trials were **1.31 mm** and
**0.00933 rad**. This evidence covers executable fragment approaches and
physical weld retention with a fixed reference body. The separate
manipulation tests cover physical fingers. [First order video](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/fixture_023/order-0-2-3.mp4) ·
[Second order video](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/fixture_230/order-2-3-0.mp4) ·
[Final view](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/fixture_023/final.png)

Both orders also passed the production geometric and physical scorers at
each 2 ms substep over a 0.500 s force-release dwell. The full assembly
remained connected through three measured welds, with zero solver warnings.
[First score receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/scored_orders/order-0-2-3.json) ·
[Second score receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/scored_orders/order-2-3-0.json)

## Collision and impact checks

- Original-mesh probes compare independent bidirectional triangle samples
  against the native SDF contact manifold evaluated at exact goal
  transforms. All six historical pairs produced native contact, with
  deepest reported penetration from 5.69 to 93.29 µm. There was one
  28.66 µm overlap across 3,072 bidirectional triangle
  samples. Sampling bounds apply to those sampled points.
- The 145-step recorded action trace produced 50 simultaneous
  force-bearing contact points, with a maximum per-point normal force of
  0.172 N between the real left middle fingertip and fragment 0.
  The debug view shows fragment SDFs in blue, native contact points, and
  solver contact forces. [Native contact overlay](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/validation_v2/native_fingertip_contact.png)
- Five hundred independently seeded in-limit robot postures gave 3
  arm–arm, 2 hand–hand, and 496 same-side or stand-associated robot
  contacts. There were none at home. The screen deliberately initializes
  geometrically colliding postures to exercise the native masks and
  narrow-phase dispatch. Counts refer to samples with at least one contact.
- Forty-four table impacts cover speeds from 0.15 to 5 m/s at 6 cm initial
  clearance. The original historical fragment is freely simulated after
  initialization. Varying one factor at a time covers 1/2/4 ms timesteps,
  40/80/120 solver iterations, 40×10/80×20/120×30 SDF search budgets,
  0.50/0.85/1.10 tabletop friction, and 4/8/12 ms tabletop contact
  time constants.
- At the production baseline all four impacts had native contact in
  12–96 ms, no full tabletop traversal, and contact throughout the final
  150 ms. The largest transient penetration was 4.04 mm at 5 m/s. The
  deepest settled source vertices averaged 1.21–1.37 mm below the table
  with at most 2.98 µm standard deviation. The largest settled RMS speed
  was 0.65 mm/s. A 12 ms softer table reached 7.91 mm transient
  penetration at 5 m/s.
- Retain 2 ms, 80 solver iterations, 80×20 SDF search, 0.85 tabletop
  sliding friction, and the 8 ms tabletop contact time constant for this
  configuration. Lower solver iterations gave the same result in this
  isolated drop. The broader benchmark still exercises multi-body
  coupling and hand contacts. These trials bound specific directions,
  shapes, and speeds.

## Throughput

Each mode ran 40 controls at 50 Hz, with automatic attachment and a free
anchor in the historical validation scene. Timing starts after the settled
reset and camera allocation. Rendering used OSMesa with two Mesa threads
and a 320 × 240 viewport.

| Observation mode | Control steps per wall second | Simulated seconds per wall second |
| --- | ---: | ---: |
| State only | 27.93 | 0.559 |
| One RGB camera | 1.94 | 0.0388 |
| Four RGB and depth cameras | 0.514 | 0.0103 |

These rates are measured on the shared Maxwell CPU. [Raw timing, collision, and impact measurements](/local_data/yz11445/experiments/AssemblyBench/reversible/physics/validation_v2/physics.json)

## Reproduction

```bash
workspace=/local_data/yz11445
bench_python="$workspace/envs/assemblybench/bin/python"
legacy="$workspace/datasets/generated/AssemblyBench/mug_187859_legacy"
audit="$workspace/experiments/assembly_bench/astra_sequence_four_01/187859d3c3a2fd23f54e1b6f41fdd78a/audit.json"
finger_trace="$workspace/experiments/AssemblyBench/robot_validation/fingertip_contact.actions.npy"
MUJOCO_GL=osmesa LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$bench_python" \
    -m assemblybench.validation.physics "$legacy" --replay --finger-trace "$finger_trace" \
    --output "$workspace/experiments/AssemblyBench/physics_repeat"
MUJOCO_GL=osmesa LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$bench_python" \
    -m assemblybench.validation.fixture "$legacy" "$audit" --video --order 0,2,3 --order 2,3,0 \
    --output "$workspace/experiments/AssemblyBench/fixture_repeat"
ASSEMBLYBENCH_VALIDATE_HISTORICAL=1 OPENBLAS_NUM_THREADS=1 "$bench_python" \
    -m pytest tests/test_physics_validation.py -q
```

Choose fresh output directories. The order witness file stays in the trusted
offline validator and supplies no benchmark observation.
