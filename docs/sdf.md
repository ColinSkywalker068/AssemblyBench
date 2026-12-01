# Native fragment contacts

Each fragment supplies one complete, outward-wound source triangle mesh in its
metric body frame. MJCF uses it in a collision geom of type `sdf` and a
separate, noncolliding visual geom of type `mesh`. Both geoms refer to the
same asset and have the same local transform. MuJoCo generates its native
signed-distance octree during compilation. AssemblyBench checks
`mjGEOM_SDF`, the mesh reference, the allocated octree, the absence of a
plugin override, and the corresponding visual for every fragment.

MuJoCo 3.4.0 already compiles native mesh SDFs. Its mesh–SDF dispatch sends
hand meshes through the generic SDF path and indexes a mesh octree array using
the mesh geom's ID. The task's compiled robot has separate mesh and geom ID
spaces. AssemblyBench pins **MuJoCo 3.17.0**, whose mesh–SDF dispatcher
traverses the robot mesh's BVH and checks its triangles against the fragment
SDF. The newer engine also improved finite tabletop contact detection in the
measurements below. The EFE asset conversion remains separately pinned to
3.4.0 for stable asset hashes. [Native SDF compilation in 3.4.0](https://github.com/google-deepmind/mujoco/blob/3.4.0/src/user/user_mesh.cc#L774) · [3.4.0 mesh–SDF dispatch](https://github.com/google-deepmind/mujoco/blob/3.4.0/src/engine/engine_collision_sdf.c#L289) · [3.17.0 mesh–SDF dispatch](https://github.com/google-deepmind/mujoco/blob/3.17.0/src/engine/engine_collision_sdf.c#L970)

## Search and settling

`sdf_initpoints` sets the collision search start count and `sdf_iterations`
sets the iteration budget. The benchmark uses **80 starts and 20 iterations**.
In an isolated replay of the historical four-piece mug, each depth was tested
against the three free fragments at four tabletop yaw angles. The table used
the same finite box and contact settings as the benchmark. The timing column
measures 500 physics substeps on Maxwell and excludes compilation, robot
dynamics, and rendering.

| Starts / iterations | Contacts at 0.25 mm | Contacts at 0.5 mm | Contacts at 1 mm | Deepest vertex below table after 1 s | Wall time for 1 s simulation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 / 5 | 1/12 | 3/12 | 9/12 | 270.9 mm | 0.07 s |
| 20 / 10 | 4/12 | 9/12 | 12/12 | 203.4 mm | 0.24 s |
| 40 / 10 | 4/12 | 9/12 | 12/12 | 4.45 mm | 0.46 s |
| **80 / 20** | **7/12** | **10/12** | **12/12** | **2.07 mm** | **0.79 s** |
| 120 / 30 | 8/12 | 11/12 | 12/12 | 2.03 mm | 1.12 s |

A body had passed through the tabletop at each of the two lowest search
budgets. Table geom priority 1 applies the table's four-dimensional friction
and `solref=".008 1"` directly to tabletop contacts. An isolated three-second
replay with that priority kept the three loose fragments on the original
table. At priority 0, one fragment rolled off as the solver mixed the table
and fragment contact parameters. Robot–fragment and fragment–fragment
contacts retain their own parameters.

At the historical mug's exact target poses, the 80/20 probe detected native
contacts for all six fragment pairs. The deepest contact in each pair ranged
from 6 to 93 μm. This is a geometric collision probe at initialized poses.
The assembled pieces must support one another or be held by the hands during
a rollout. A contact candidate at a target pose supplies no evidence that a
hand can reach it or that the assembled mug survives release.

For comparison, the stock 40/10 search in 3.4.0 missed all twelve finite box
contacts at 1 mm penetration in the initial engine comparison. Tests with an
infinite plane yielded better settling and use MuJoCo's plane support-point
dispatch. The benchmark uses a finite box so fragments can fall from the
edges and its tabletop contacts exercise the fragment SDF.

A separate full-robot rollout started from a settled released-mug layout
with seed 1729. Two wrist IK targets and 120 joint-position action rows
moved the right index and middle pads into contact with loose fragment 1.
The solver reported positive normal forces, and the fragment moved 2.60
mm over the 2.4 s rollout. This establishes finger–fragment contact during
actuated motion. Grasping, lifting, and bilateral assembly require separate
trials. [Contact trace](/local_data/yz11445/experiments/assemblybench_mujoco/physical_tap.json) · [Reproduction driver](/local_data/yz11445/experiments/assemblybench_mujoco/physical_tap_driver.py)

## Distance-field accuracy

The offline probe reads the compiled octree and compares it with closest
triangle distances and containment on the same full-resolution source. It
samples the surface, six near-surface offsets, and the local bounding box.
Each of the original mug's SDF octrees reached depth 6 with 32,985 to 42,561
nodes. Across its four fragments:

- The per-fragment 95th percentile absolute error on the exact surface was
  0.36–0.50 mm. The largest sampled surface error was 2.15 mm.
- The per-fragment 95th percentile near-surface error was 0.41–0.56 mm.
- There were 134 sign disagreements among 6,132 probes whose reference
  distance was at least 0.1 mm from zero. The majority were 0.25 mm inward
  samples.

On a separate released three-piece mug scaled to 0.18 m, the per-fragment
95th percentile surface error was 0.06–0.33 mm, with 140 sign disagreements
among 4,600 near-surface probes. All eight tested tabletop poses at 0.25 mm
penetration produced contacts at the chosen budget. Its two free fragments'
lowest vertices finished 0.06 mm and 0.22 mm below the tabletop after 1 s.

Finite octree resolution and limited contact-search iterations matter for
thin shell walls, handle gaps and closely fitting fracture interfaces. The
robot-contact kernels also have a finite contact budget. Source mesh checks
and the collision type check establish what was compiled. The sampled error
and search results characterize selected cases. They cannot certify signed
distance or reliable contacts at every point of an arbitrary imported object.

## Reproduce the measurements

```bash
OPENBLAS_NUM_THREADS=1 python -m assemblybench.sdf_diagnostics \
  /local_data/yz11445/datasets/generated/AssemblyBench/mug_187859_legacy \
  --replay --output /local_data/yz11445/experiments/new_sdf_measurement.json
```

Pass `--table plane` for the halfspace control and `--table-priority 0` to
measure the mixed parameters. Use `--samples 0` for contact and settling
measurements without mesh-distance sampling.

Saved Maxwell results are [historical mug, finite table](/local_data/yz11445/experiments/assemblybench_mujoco/sdf_legacy_box_priority1.json), [released mug, finite table](/local_data/yz11445/experiments/assemblybench_mujoco/sdf_released_box_priority1.json), and [three-second solver comparison](/local_data/yz11445/experiments/assemblybench_mujoco/sdf_legacy_solref_sweep.json).
