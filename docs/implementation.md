# MuJoCo migration design and implementation

AssemblyBench is an independent Python package. Benchmark episodes consume a
versioned local fragment bundle imported directly from an official Breaking
Bad compressed ZIP. The bundle owns identity, geometry, rigid transforms,
masses and inertia. Episodes use seeded layouts. Archived Assembly Sim data
can be read by the diagnostic harness.

Use EFE's pinned Marvin stand and Wave mounting recipe, keeping the robot's
compiled actuator layout. Compose a new workcell around it. MuJoCo 3.17.0 can
compile an SDF directly from the geom's mesh asset. Use this engine path and
check the compiled types, data and contact pairs. Keep the original triangle
surface for rendering and reject meshes that fail closed-solid topology, winding, component, or mass-property checks.

Expose a Python reset/step/observe/render interface, absolute position targets,
and wrist IK as a controller over the same actuators. Pose and native contact
metrics score trajectories with a steady-pose dwell and an episode horizon.
All fragments move through simulated dynamics during benchmark episodes.

## Implementation and checks

- Conversion and layout. Round-trip IDs, geometry and transforms; reject
  corrupt or open solids; compare seeded layouts and imported settings.
- Robot composition. Verify source digests, mounts, both hands, actuator order
  and finite limits in the compiled model.
- Collision. Verify native SDF compilation, geometric error near fracture
  surfaces, finger/table/fragment pair contacts, and search cost.
- Runtime. Verify reset equivalence, actuator sync and saturation, camera
  projection, wrist IK, released assembly scoring, and episode timeout.
- Run the published commands on released Breaking Bad patterns. Render
  through CPU OSMesa and save run receipts.
