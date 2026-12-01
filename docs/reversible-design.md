# Reversible fragment assembly design

Use EFE's runtime weld activation pattern. Compile inactive body welds for
private, geometry-verified mating pairs. At engagement, write the achieved
body-to-body transform into the weld and activate it without changing positions
or velocities. Keep native collisions enabled. Fragments stay dynamic under the default setup. An optional historical
fixture pins the component connected to its tabletop anchor.

Detect mating surfaces from opposed original triangles at their source
assembly transforms. Screen live candidates by relative translation, rotation,
surface coverage, penetration, and relative twist. Use physics-time dwell.
Evaluate convergence at physics substeps with the existing implicitfast
integrator. The mechanism accepts a constraint only if it connects two
different components. Deliberate detachment opens a cut in the forest and
disarms all candidate edges crossing it until cooldown and measured separation.

Score anchor-relative global geometry and physical weld connectivity and
stability independently. Require both over the terminal dwell. A policy
runner should receive only public observations, actions and terminal outcome.
The task operator owns the evaluator, model, assets, event reports and
detach authority.

Verify with native dynamic fixtures and the full robot. Fixture-driven
approaches isolate contact geometry and attachment mechanics. Robot-driven
rollouts separately validate grasping and manipulation. Compare requested
motions against recorded forces, clearances and failures. Benchmark rendering
and stepping separately and preserve reproducible reports.
