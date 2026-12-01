# Fragment assets and layouts

Benchmark episodes require a fracture imported directly from an official Breaking Bad compressed ZIP. The importer writes a standalone directory with `assemblybench.json` and one metre-scale OBJ per fragment. Each fragment keeps its numeric source ID even when IDs have gaps. The manifest contains transforms, mass properties, original archive member and converted mesh SHA-256 digests, and geometry diagnostics.

## Import a Breaking Bad pattern

Use `assemblybench convert ARCHIVE OUTPUT --prefix PATH_IN_ZIP`. The archive is an operator-supplied copy of the official release. The bundle records its source member digests for reproducibility.

Set `meters_per_unit` when a source object's scale is known. Without it the largest extent of all assembled pieces together becomes 0.18 m by default. Adjust that size with `max_extent_m`. The default density is 1000 kg/m³. Conversion calculates each COM and full inertia tensor by solid integration after scaling. It translates the mesh to its COM, then records the inverse translation in `T_A_F`, which maps fragment-local coordinates to the shared assembly frame.

For a released compressed archive, point `prefix` at the selected pattern. AssemblyBench reads the model's OBJ and sparse label map and classifies triangles by their first vertex as in the released decompressor. It records the SHA-256 of each authority file in the ZIP and reports any faces without a valid label. The same conversion path works for non-mug categories whose OBJ axes already match the intended assembly orientation.

The original chip cutoff is applied to the released pieces at import. The
importer measures signed material volume on the original triangles. Opposing
internal faces cancel when calculating the intact object's volume. It omits
each fragment strictly below `--min-volume-fraction` (default `0.025`). The
remaining pieces keep their released IDs, scale, and relative target geometry,
with gaps where pieces were omitted. Scale comes from the full unfiltered
pattern. The `volume_filter` receipt records the cutoff, intact volume,
fragment counts, and retained and omitted IDs and fractions. An import with
fewer than two retained fragments fails before publishing a bundle. Pass
`--min-volume-fraction 0` or `min_volume_fraction=0` to keep all released
pieces. Reimport older benchmark bundles to record the receipt.

```python
from assemblybench.assets import convert_released

bundle = convert_released(
    "/path/to/everyday_compressed.zip",
    "/path/to/new/mug_bundle",
    prefix="everyday_compressed/Mug/b88bcf33f25c6cb15b4f129f868dedb/fractured_65",
)
```

The derived export welds exact duplicate vertices, drops zero-area triangles, resolves exact duplicate face representations, and corrects a globally inverted closed solid. It reports every operation. Coordinates other than the requested scale and COM translation are preserved. Open or nonmanifold surfaces, inconsistent winding, multiple face-connected shells, and invalid volume or inertia fail conversion with piece-specific evidence. In particular, a released pattern can contain a nonmanifold fragment. The importer leaves its mating surfaces to the source generator. Raw input should be free of geometric self-intersections. The topology audit does not certify that condition.

## Archived diagnostics

```python
bundle = convert(
    "/path/to/scene_0/scene_manifest.json",
    "/path/to/new/migrated_bundle",
)
```

Low-level conversion of historical Isaac manifests and standalone OBJ fixtures is retained for regression tests and reproducing earlier diagnostics with `Environment.for_validation`. These bundles are ineligible for benchmark episodes. The recorded Isaac asset hash and each listed artifact hash must verify. Supply `asset_path` for moved assets. Imported geometry, scale, COM, inertia, fragment order and poses are preserved.

`layout(bundle, seed, replay=True)` returns the saved realized pose and GT arrays, translated by +0.62 m in X and by the difference in table heights. This preserves frame rotations and relative positions. In the historical scene the new tabletop is at Z = 0.82 m, up from 0.75 m. Geometry and rigid transforms travel through homogeneous matrices, so old quaternion serialization does not affect the conversion.

`layout(bundle, seed, arrangement="scattered")` generates a deterministic initial state. `organized` chooses from a grid. The generator chooses candidate resting orientations from the actual mesh, rotates them around Z, and keeps staging footprints separate from each other and the assembled target. A bottom-contacting fragment supplies the upright assembly reference and remains free to move. An explicit reference ID must also contact the bottom of the target geometry. A seed controls target position, placement, and pose independently.

The layout generator proposes likely resting orientations first and
widens the orientation search on later attempts. At each fresh reset, a
small seeded tilt perturbs each proposal and places the lowest mesh point
of every free fragment 12 mm above the table. Gravity and contact determine
the final pose, including for the fragment used as the scoring reference.
The reset gate samples every 50 ms and requires 2 s with load-bearing
table contact, at most 0.5 mm of translation drift and 0.01 rad of rotation
from the start of that window. For each fragment, the net upward force from
table contacts must average within 20% of its weight. The check uses the
signed world-vertical component of the MuJoCo contact forces. It also screens for contacts with other
fragments or robot links, tabletop overhang, and mesh points more than
4 mm below the surface. Seeding covers retries. [MuJoCo contact force API](https://mujoco.readthedocs.io/en/3.17.0/APIreference/APIfunctions.html#mj-contactforce)

Fresh validation episodes use the same settling gate. Playback of recorded
diagnostic trajectories can explicitly request
`Environment.for_validation(..., archived_reset=True)` to reproduce the
older initialization protocol.
