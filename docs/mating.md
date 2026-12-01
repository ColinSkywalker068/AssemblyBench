# Private mating-surface evidence

The asset stores one rigid transform from each fragment frame into the
shared assembly frame. For each unordered pair, the verifier transforms
the original triangles into that frame, finds triangles with opposing
normals on the same plane, and clips them to their overlapping polygons.
The clipping follows Assembly Sim's task-layer interface construction and
supports different tessellations on opposite sides of a fracture. A point
or edge touch has zero area and carries no mating evidence. Positive-area
portions claimed by multiple other fragments disqualify the disputed pairs.
A pair's GT transform maps the right fragment into the left fragment's
frame. The construction has no sequence or dependence on the fixture.

The default geometry discovery uses a 2 µm plane tolerance, opposing
normal cosine of 0.999, and a 2 mm² minimum total area. These bounds
account for mesh roundoff and exclude tiny incidental overlaps. Geometry
alone cannot distinguish an intentional mating face from a substantial
accidental coincident face. The method may miss interfaces represented
with an explicit clearance, independently approximated curved surfaces,
or a very small contact patch.

At runtime, the verifier transforms 128 paired area-weighted witnesses
into their achieved world poses. It measures their separation and signed
closing depths across each source surface. Coverage is the fraction of
the paired sample within the requested separation, and reported closing
depth is the largest penetration estimate in either direction. Paired
witnesses conservatively reject tangential slips that exceed the gap
limit even if different portions of those surfaces still touch. The
physical runtime also checks MuJoCo's current penetrating contacts.
An optional native contact count identifies contacts near sampled mating
patches. That count is diagnostic because SDF search can miss shallow
contacts.

The independent GT audit probes original triangle solids in both
directions with deterministic surface and mating-patch samples. These
tests give the maximum **sampled** penetration and minimum sampled
surface distance. They do not establish continuous clearance along an
insertion path or prove that every point in a mesh is intersection-free.

| Asset | Verified mate pairs | Largest sampled GT penetration | Interface inference |
| --- | ---: | ---: | ---: |
| Historical mug, four fragments | 6 | 0.0028 mm | 1.28 s |
| Released mug, three fragments | 2 | <0.000001 mm | 0.37 s |
| Released DrinkBottle, four fragments | 3 | 0.0223 mm | 0.21 s |
| Released mug, two fragments | 1 | 0.0028 mm | 0.33 s |
| Released mug, nineteen fragments | 28 | 0.0406 mm | 1.17 s |

The three-piece released mug has interfaces 0–1 and 0–2. The two loose
pieces carry no mating-patch evidence with each other. Both can be tested
at either order of assembly. The geometric interface list alone does
not establish either order dynamically.

These assets and reports belong to the trusted evaluation process.
A policy should receive camera and proprioceptive observations from that
process and submit action targets. A local process handed the simulator
model, bundle, or these diagnostic reports can inspect the private data.

[Measured historical mug](/local_data/yz11445/experiments/AssemblyBench/reversible_mates/mug_187859_legacy.json) ·
[Measured released mug](/local_data/yz11445/experiments/AssemblyBench/reversible_mates/mug_b88bcf_fractured_65.json) ·
[Measured DrinkBottle](/local_data/yz11445/experiments/AssemblyBench/reversible_mates/drink_bottle_7d41c6_fractured_27.json)
