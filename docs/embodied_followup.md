# Embodied follow-up trials

The archived trajectories contain 58-dimensional stock Sharpa and Marvin
position targets. Object disturbances during the rollouts come from native
contacts. The experiments use the existing MuJoCo version, collision settings,
and assembly criteria.

## Mug assembly

The left Wave hand pushed a released two-piece mug
`b88bcf33f25c6cb15b4f129f868dedb/fractured_57` to a complete assembly.
Both fragments were free on the stock tabletop. This diagnostic start
placed the mug on its side with a 10 mm mating gap and settled the pieces
under physics before the rollout. It exercises seating and release from
a pre-staged state. A normal benchmark reset instead scatters the fragments
in independently chosen poses.

The replay activated the weld at 4.052 s with 37 native patch contacts,
50.78% patch coverage, 1.172 mm relative translation error and 0.0183 rad
relative orientation error. The independently replayed trace first passed
both default terminal checks with the release criterion at 4.780 s.
It ended with 1.128 s of released dwell and zero robot contacts on the
fragments. A hold-only control from the same initialization formed no
weld and failed both checks. [Seating video](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/two_piece/verified/seating.mp4) ·
[Replay receipt](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/two_piece/verified/replay.json) ·
[Hold-only control](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/two_piece/hold_only/replay.json)

The three-piece benchmark trial used the released
`b88bcf33f25c6cb15b4f129f868dedb/fractured_65` under ordinary seeded resets.
The original grasp seated the wrist centre below the table in the target
configuration. A new grasp screen checked both pickup and seating wrist
poses. The servo-only grasp lifted fragment 1 about 50 mm. In the first
transport trial the wrist retained the fragment during additional lift,
then lost contact during the combined translation and rotation toward the
cup. [Original grip endpoint screen](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/three_piece/endpoint_search.log) ·
[Transport trial](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/three_piece/seating_right_seed_0_route_2.json)

Separating translation from rotation and slowing the carry did not resolve
the grasp slip. The three-piece pattern remains unassembled from a normal
scattered reset. [Slower transport trial](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/three_piece/seating_slow_right_seed_0_route_2.json)

## Controlled handover

The right hand lifted a 30.2 g released mug fragment from standard reset
(seed 9) and moved it into the shared workspace. The left hand preloaded
the opposing fingertip contacts before the right hand opened and withdrew.
The frozen trace replayed through the ordinary benchmark with every
fragment dynamic and assembly attachments enabled. The verifier checked
every control for a nonzero auxiliary force or active equality.

The verified receiver-only window lasted 0.96 s, with 117.18 mm minimum
table clearance and 28.72 mm donor withdrawal from the last contact overlap.
The fragment moved at most 2.83 mm and 0.099 rad relative to the receiver wrist.
Mean upward receiver load was 0.2974 N for a fragment weight of 0.2966 N.
The archived replay also passed in the fixed-anchor diagnostic environment.
[Handover and donor retreat video](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/handover_with_retreat.mp4) ·
[Standard benchmark receipt](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/benchmark_free_final.json) ·
[Frozen actuator trace](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/handover_verified_targets.npz) ·
[Verifier](/local_data/yz11445/experiments/AssemblyBench/embodied_followup/handover/verify_handover.py)
