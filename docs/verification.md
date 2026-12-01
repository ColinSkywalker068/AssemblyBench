# Maxwell verification

New benchmark runs use released Breaking Bad fractures and free fragments.
The entries involving the historical four-piece mug below are archived
diagnostics and are excluded from the benchmark. The released three-piece
mug has a current headless run with all fragments free.
[Official free-fragment run](/local_data/yz11445/experiments/AssemblyBench/reversible/official_free_mug_65/run.json)

The volume-filter test imported official mug pattern `mode_6` with the
default 2.5% cutoff. It kept five of six released fragments and omitted
fragment 5, which contained 0.483% of the intact volume. The five-fragment
bundle ran headlessly with free fragments in MuJoCo.
[Import receipt](/local_data/yz11445/datasets/generated/AssemblyBench/mug_b88bcf_mode_6_filtered/assemblybench.json) ·
[Run receipt](/local_data/yz11445/experiments/AssemblyBench/reversible/official_chip_filter_mode_6/run.json)

The gravity-drop reset for the same five-fragment pattern accepted a layout
after 3.2 simulated seconds, including two seconds of qualifying support and
low drift. Each fragment had force-bearing table contact at all 900 sampled
control ticks during an 18-second idle hold. The largest displacement was
0.361 mm and maximum sampled mesh penetration below the tabletop was 0.783 mm.
[Settling receipt](/local_data/yz11445/experiments/AssemblyBench/scene_visualizations/mug_mode_6_seed7_settled/render_receipt.json) ·
[Settled tabletop](/local_data/yz11445/experiments/AssemblyBench/scene_visualizations/mug_mode_6_seed7_settled/table.png)

The shared fresh-reset protocol was verified on four layouts across two
released mug patterns and one released DrinkBottle pattern. Both placement
modes were exercised. Each piece's mean upward tabletop force during the
accepted dwell was within 1% of its weight. During idle holds of 5–18 s,
all fragments had load-bearing support at every sampled control tick.
Maximum displacement across these trials was 0.361 mm.
[Five-piece mug](/local_data/yz11445/experiments/AssemblyBench/reversible/universal_settling/mug5_scattered.json) ·
[Scattered three-piece mug](/local_data/yz11445/experiments/AssemblyBench/reversible/universal_settling/mug3_scattered.json) ·
[Organized three-piece mug](/local_data/yz11445/experiments/AssemblyBench/reversible/universal_settling/mug3_organized.json) ·
[Organized DrinkBottle](/local_data/yz11445/experiments/AssemblyBench/reversible/universal_settling/bottle3_organized.json)

The tests and runs below used CPU physics and, for the images, OSMesa software
rendering. The runtime was MuJoCo 3.17.0 with 80 SDF starts and 20 iterations.
The separate EFE asset builder reproduced the original pinned hashes using
MuJoCo 3.4.0.

| Case | Source and setup | Evidence |
| --- | --- | --- |
| Historical four-piece mug | Assembly Sim's exact original scale, fragment IDs, body-local triangles, full inertia tensors, GT transforms and replay layout. Common world translation moves it to the new tabletop. | [Run and SDF receipt](/local_data/yz11445/experiments/AssemblyBench/legacy_mug_v1/run.json) · [Scene and reset keyframe](/local_data/yz11445/experiments/AssemblyBench/legacy_mug_v1/scene.xml) |
| Released three-piece mug | Direct import from the released Breaking Bad archive and a scattered reset. | [Run](/local_data/yz11445/experiments/AssemblyBench/released_mug/run.json) · [Overview](/local_data/yz11445/experiments/AssemblyBench/released_mug/overview_initial.png) |
| Released four-piece DrinkBottle | Direct import of a different object class and an organized reset. | [Run](/local_data/yz11445/experiments/AssemblyBench/released_bottle/run.json) · [Overview](/local_data/yz11445/experiments/AssemblyBench/released_bottle/overview_initial.png) |

The historical mug repeated bit-identical reset joint state across 13
configurations. Six seeds each exercised scattered and organized placement,
and the last configuration replayed the Isaac scene. At accepted reset
every loose fragment had finite tabletop support and contact-free separation
from the robot and other fragments. The stored 80-step traces for the
historical and released mugs reproduced their initial and final receipts
and terminal outcomes. [Reset matrix](/local_data/yz11445/experiments/AssemblyBench/reset_matrix.json)

The historical camera capture includes synchronized RGB, depth in metres and
a calibration receipt for each installed camera. Back-projecting sampled
points on all four views recovered the table height to within 0.2 mm.
[Overview](/local_data/yz11445/experiments/AssemblyBench/legacy_mug_v1/overview_initial.png) ·
[Table camera](/local_data/yz11445/experiments/AssemblyBench/legacy_mug_v1/table_initial.png) ·
[Left wrist](/local_data/yz11445/experiments/AssemblyBench/legacy_mug_v1/left_wrist_camera_initial.png) ·
[Right wrist](/local_data/yz11445/experiments/AssemblyBench/legacy_mug_v1/right_wrist_camera_initial.png)

Two independent action rollouts made physical contact with loose SDF fragments.
The historical mug's replay reached 50 simultaneous force-bearing
fingertip contacts at step 145. A separate released-mug tap moved a fragment
2.60 mm. Shared-workspace testing found 65 of 120 reachable wrist targets for
both arms in the empty workcell. These runs establish contact and reachable
endpoints. Physical grasp lifts, handovers and a complete policy-driven
assembly have yet to be demonstrated. [Historical contact replay](/local_data/yz11445/experiments/AssemblyBench/contact_replay/run.json) ·
[Contact screenshot](/local_data/yz11445/experiments/AssemblyBench/robot_validation/fingertip_contact_table.png) ·
[Released-mug tap](/local_data/yz11445/experiments/assemblybench_mujoco/physical_tap.json) ·
[Reach screen](/local_data/yz11445/experiments/AssemblyBench/robot_validation/shared_workspace.json)

The historical mug lost contact connectivity after 20 ms when initialized
at the exact target and released under gravity. The released mug and bottle
met the pose, contact and speed criteria at all probed times through 0.5 s.
This motivated the optional no-robot-contact criterion and hand-supported
default. These initial-state probes establish neither insertion paths nor
successful agent episodes. [Goal-state diagnostic](/local_data/yz11445/experiments/AssemblyBench/asset_import/gt_free_stability.json)

The desktop viewer command uses MuJoCo's native GLFW viewer. CLI replay
and rendering were exercised headlessly on Maxwell.
