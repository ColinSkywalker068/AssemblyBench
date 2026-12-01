"""Portable Breaking Bad fragment bundles and tabletop layouts."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy import sparse
import trimesh


TABLE_Z = 0.82
WORKSPACE_MIN = np.array((.28, -.48))
WORKSPACE_MAX = np.array((1.05, .48))
TARGET_XY = np.array((.58, 0.))
ISAAC_X_OFFSET = .62
MANIFEST = "assemblybench.json"
RAW_TREE = Path("/local_data/yz11445/datasets/raw")
PIECE_NAME = re.compile(r"piece_(\d+)\.obj", re.IGNORECASE)
RELEASE_FORMAT = "breaking_bad_compressed_zip"
DEFAULT_MIN_VOLUME_FRACTION = 1 / 40


class LayoutError(ValueError):
    """A seed could not place the requested geometry on the tabletop."""


@dataclass(frozen=True)
class Fragment:
    id: int
    mesh: Path
    vertices: np.ndarray
    faces: np.ndarray
    mass: float
    inertia: np.ndarray
    T_A_F: np.ndarray
    quality: dict


@dataclass(frozen=True)
class Bundle:
    path: Path
    fragments: tuple[Fragment, ...]
    anchor_id: int
    provenance: dict
    bundle_hash: str
    legacy_initial: np.ndarray | None = None
    legacy_goals: np.ndarray | None = None
    legacy_table_z: float | None = None


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _content_hash(data):
    return _digest(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def _load_manifest(path):
    body = json.loads(path.read_text())
    if not isinstance(body, dict):
        raise ValueError(f"{path}: expected manifest object")
    return body


def _verified_manifest(path, field):
    body = _load_manifest(path)
    identifier = body.pop(field, None)
    if identifier != _content_hash(body):
        raise ValueError(f"{path}: manifest integrity failure")
    body[field] = identifier
    return body


def _verified_file(root, relative, expected):
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"asset integrity failure: {relative}")
    data = path.read_bytes()
    if _digest(data) != expected:
        raise ValueError(f"asset integrity failure: {relative}")
    return path, data


def _read_obj(data, label):
    # Keep face order: the released sparse vertex-label matrix indexes the
    # original OBJ vertex rows, and Isaac mesh correspondence depends on faces.
    vertices, faces = [], []
    for line in data.decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] == "v":
            if len(fields) < 4:
                raise ValueError(f"{label}: malformed OBJ vertex")
            vertices.append(tuple(map(float, fields[1:4])))
        if fields[0] == "f":
            if len(fields) != 4:
                raise ValueError(f"{label}: expected a triangulated OBJ")
            indices = [int(item.split("/")[0]) for item in fields[1:]]
            if 0 in indices or any(index < -len(vertices) for index in indices):
                raise ValueError(f"{label}: invalid OBJ vertex index")
            faces.append([index - 1 if index > 0 else len(vertices) + index for index in indices])
    return _validate_arrays(np.asarray(vertices), np.asarray(faces), label)


def _validate_arrays(vertices, faces, label):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer) or len(faces) < 4
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f"{label}: invalid triangle mesh")
    return vertices.astype(float), faces.astype(np.int64)


def _write_obj(path, vertices, faces):
    # Float64 coordinates round-trip exactly, and the body origin stays at COM.
    with path.open("w", encoding="utf-8") as out:
        np.savetxt(out, vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(out, faces + 1, fmt="f %d %d %d")


def _clean_surface(vertices, faces):
    """Remove only exact representational defects, preserving triangle geometry."""
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    triangles = unique[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    nondegenerate = np.any(normals != 0, axis=1)
    faces = faces[nondegenerate]
    canonical_order = np.argsort(faces, axis=1)
    canonical = np.take_along_axis(faces, canonical_order, axis=1)
    parity = np.sum(canonical_order[:, :1] > canonical_order[:, 1:], axis=1)
    parity += canonical_order[:, 1] > canonical_order[:, 2]
    _, groups, counts = np.unique(canonical, axis=0, return_inverse=True, return_counts=True)
    groups = groups.reshape(-1)
    keep = np.ones(len(faces), dtype=bool)
    cancelled, duplicate = 0, 0
    candidates = np.flatnonzero(counts[groups] > 1)
    by_group = {}
    for index in candidates:
        by_group.setdefault(groups[index], []).append(index)
    for group in by_group.values():
        positive = [index for index in group if parity[index] % 2 == 0]
        negative = [index for index in group if parity[index] % 2 == 1]
        pair_count = min(len(positive), len(negative))
        keep[positive[:pair_count] + negative[:pair_count]] = False
        cancelled += pair_count * 2
        extra = (positive[pair_count:] + negative[pair_count:])[1:]
        keep[extra] = False
        duplicate += len(extra)
    mesh = trimesh.Trimesh(unique, faces[keep], process=False)
    mesh.remove_unreferenced_vertices()
    flipped = bool(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume < 0)
    if flipped:
        mesh.invert()
    return mesh, {
        "exact_vertex_merges": len(vertices) - len(unique),
        "removed_unreferenced_vertices": len(unique) - len(mesh.vertices),
        "removed_zero_area_faces": int((~nondegenerate).sum()),
        "removed_duplicates": duplicate,
        "cancelled_opposing_faces": cancelled,
        "global_winding_flip": flipped,
        "surface_displacement_m": 0.,
    }


def _audit(mesh, label, repairs=None):
    edge_counts = np.bincount(mesh.edges_unique_inverse)
    face_components = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1,
    )
    quality = {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "components": len(face_components),
        "boundary_edges": int(np.sum(edge_counts == 1)),
        "nonmanifold_edges": int(np.sum(edge_counts > 2)),
        "zero_area_faces": int(np.sum(mesh.area_faces == 0)),
        "minimum_triangle_area_m2": float(mesh.area_faces.min()) if len(mesh.faces) else None,
        "volume_m3": float(mesh.volume),
        "repairs": repairs or {},
    }
    if (not mesh.is_volume or quality["components"] != 1 or quality["nonmanifold_edges"]
            or quality["zero_area_faces"]):
        raise ValueError(f"{label}: expected one watertight, consistently wound, nondegenerate positive solid; "
                         f"diagnostics {quality}")
    return quality


def _released_volume_filter(vertices, faces, assigned, ids, minimum):
    # Signed tetrahedra from the original compressed triangles. Oppositely
    # wound internal faces cancel in the total, leaving the intact solid.
    centered = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    a, b, c = centered[faces].transpose(1, 0, 2)
    signed = np.einsum("ij,ij->i", a, np.cross(b, c))
    total = float(signed.sum())
    volumes = np.array([signed[assigned == identifier].sum() for identifier in ids])
    if (not np.isfinite(total) or total <= 0 or not np.isfinite(volumes).all()
            or np.any(volumes <= 0) or not np.isclose(volumes.sum(), total, rtol=1e-5, atol=0)):
        raise ValueError("Released fragment volumes must be positive and conserve the intact solid volume")
    fractions = volumes / total
    keep = fractions >= minimum
    return {
        "minimum_fraction": minimum,
        "intact_volume_source_units_cubed": total / 6,
        "raw_count": len(ids),
        "count": int(keep.sum()),
        "fragment_ids": ids[keep].tolist(),
        "volume_fractions": fractions[keep].tolist(),
        "omitted_fragment_ids": ids[~keep].tolist(),
        "omitted_volume_fractions": fractions[~keep].tolist(),
    }


def _released_fragments(archive, prefix, *, min_volume_fraction=None):
    label_path = prefix + "/compressed_fracture.npy"
    model = str(PurePosixPath(prefix).parent)
    inputs = {
        name: archive.read(name) for name in (
            model + "/compressed_mesh.obj", model + "/compressed_data.npz", label_path,
        )
    }
    vertices, faces = _read_obj(inputs[model + "/compressed_mesh.obj"], model)
    mapping = sparse.load_npz(BytesIO(inputs[model + "/compressed_data.npz"])).tocsr()
    labels = np.load(BytesIO(inputs[label_path]), allow_pickle=False)
    if (labels.ndim != 1 or labels.dtype.kind not in "biuf" or not len(labels)
            or mapping.shape != (len(vertices), len(labels))
            or not np.isfinite(mapping.data).all()
            or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels))))):
        raise ValueError(f"{label_path}: invalid released label mapping")
    # Match the upstream decompressor's first-vertex face-labelling rule.
    assigned = np.asarray(mapping[faces[:, 0]] @ labels).ravel()
    rows = []
    for identifier in np.unique(labels).astype(int):
        subset = faces[assigned == identifier]
        if not len(subset):
            continue
        used, inverse = np.unique(subset, return_inverse=True)
        rows.append((int(identifier), f"piece_{identifier}.obj", vertices[used],
                     inverse.reshape(subset.shape)))
    provenance = {
        "format": RELEASE_FORMAT,
        "prefix": prefix,
        "archive_members": {name: _digest(data) for name, data in inputs.items()},
        "unassigned_faces": int(np.sum(~np.isin(assigned, labels))),
        "decompression_rule": "released first-vertex face labels; exact duplicate representation cleanup",
    }
    if min_volume_fraction is not None:
        ids = np.array([row[0] for row in rows], dtype=int)
        provenance["volume_filter"] = _released_volume_filter(vertices, faces, assigned, ids, min_volume_fraction)
    return rows, provenance


def _read_raw(source, prefix, *, released_only=False, min_volume_fraction=None):
    if source.is_dir():
        if prefix is not None:
            raise ValueError("archive prefix applies only to ZIP input")
        candidates = [(p.name, p.read_bytes()) for p in sorted(source.iterdir())
                      if p.is_file() and PIECE_NAME.fullmatch(p.name)]
    elif source.suffix.lower() == ".zip":
        if not prefix or prefix.startswith("/") or ".." in PurePosixPath(prefix).parts:
            raise ValueError("provide a relative pattern prefix for ZIP input")
        prefix = prefix.rstrip("/")
        with ZipFile(source) as archive:
            if prefix + "/compressed_fracture.npy" in archive.namelist():
                return _released_fragments(archive, prefix, min_volume_fraction=min_volume_fraction)
            if released_only:
                raise ValueError(f"{prefix}: expected a released Breaking Bad compressed fracture")
            candidates = [(name, archive.read(name)) for name in sorted(archive.namelist())
                          if str(PurePosixPath(name).parent) == prefix
                          and PIECE_NAME.fullmatch(PurePosixPath(name).name)]
    else:
        raise ValueError("expected a Breaking Bad pattern directory or ZIP, or an Isaac asset/scene manifest")
    rows, sources = [], []
    for name, data in candidates:
        identifier = int(PIECE_NAME.fullmatch(PurePosixPath(name).name)[1])
        vertices, faces = _read_obj(data, name)
        rows.append((identifier, name, vertices, faces))
        sources.append({"id": identifier, "file": name, "sha256": _digest(data)})
    provenance = {"format": "breaking_bad_obj", "source_name": source.name, "prefix": prefix, "files": sources}
    receipt = source / "source_receipt.json"
    if source.is_dir() and receipt.is_file():
        provenance["source_receipt"] = _load_manifest(receipt)
    return rows, provenance


def _validate_transform(value, label):
    value = np.asarray(value, dtype=float)
    rotation = value[:3, :3] if value.shape == (4, 4) else np.empty((0, 0))
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], (0, 0, 0, 1), atol=1e-9)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=3e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=3e-6)):
        raise ValueError(f"{label}: expected a proper SE(3) transform")
    return value


def _mass_inertia(mass, inertia, label):
    tensor = np.asarray(inertia, dtype=float)
    if (not np.isfinite(mass) or mass <= 0 or tensor.shape != (3, 3) or not np.isfinite(tensor).all()
            or not np.allclose(tensor, tensor.T, rtol=0, atol=1e-12)):
        raise ValueError(f"{label}: invalid mass properties")
    moments = np.linalg.eigvalsh(tensor)
    if moments[0] <= 0 or moments[2] > moments[0] + moments[1] + 1e-12:
        raise ValueError(f"{label}: physically unrealizable principal inertia")
    return float(mass), tensor


def _validate_ids(ids):
    if (len(ids) < 2 or len(set(ids)) != len(ids)
            or any(type(value) is not int or value < 0 for value in ids)):
        raise ValueError("a fracture pattern requires at least two unique nonnegative piece IDs")


def _raw_parts(source, prefix, scale, max_extent_m, density, *, released_only=False, min_volume_fraction=None):
    rows, provenance = _read_raw(
        source, prefix, released_only=released_only, min_volume_fraction=min_volume_fraction,
    )
    _validate_ids([row[0] for row in rows])
    if scale is None:
        if not np.isfinite(max_extent_m) or max_extent_m <= 0:
            raise ValueError("max_extent_m must be finite and positive")
        # Compute the size of the original assembled surface, in its source axes.
        points = np.concatenate([vertices[np.unique(faces)] for _, _, vertices, faces in rows])
        extent = float(np.ptp(points, axis=0).max())
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError("invalid source dimensions")
        scale = max_extent_m / extent
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(density) or density <= 0:
        raise ValueError("scale and density must be finite and positive")
    if "volume_filter" in provenance:
        retained = set(provenance["volume_filter"]["fragment_ids"])
        if len(retained) < 2:
            raise ValueError(f"Volume filter at {min_volume_fraction:g} leaves fewer than two fragments")
        rows = [row for row in rows if row[0] in retained]
    parts = []
    for identifier, name, vertices, faces in sorted(rows):
        mesh, repairs = _clean_surface(vertices * scale, faces)
        quality = _audit(mesh, name, repairs)
        transform = np.eye(4)
        transform[:3, 3] = mesh.center_mass
        mass, inertia = _mass_inertia(density * mesh.volume, density * mesh.moment_inertia, name)
        parts.append(Fragment(identifier, Path(), mesh.vertices - mesh.center_mass, mesh.faces,
                              mass, inertia, transform, quality))
    provenance.update(meters_per_unit=float(scale), density_kg_m3=float(density),
                      assembly_frame="source OBJ axes, +Z upright")
    return parts, provenance


def _find_isaac_manifest(source):
    if source.is_dir():
        for name in ("scene_manifest.json", "asset_manifest.json"):
            if (source / name).is_file():
                return source / name
    if source.name in ("scene_manifest.json", "asset_manifest.json") and source.is_file():
        return source
    return None


def _legacy_poses(scene, parts):
    anchor = scene["anchor"]
    index = anchor["index"]
    if type(index) is not int or not 0 <= index < len(parts) or parts[index].id != anchor["fragment_id"]:
        raise ValueError("Isaac scene anchor index and source ID disagree")
    initial = np.stack([_validate_transform(m, "realized pose") for m in scene["realized_poses"]])
    goals = np.stack([_validate_transform(m, "goal pose") for m in scene["private_goal_poses"]])
    world = _validate_transform(scene["assembly_frame"], "assembly frame")
    expected = np.stack([world @ part.T_A_F for part in parts])
    if initial.shape != expected.shape or goals.shape != expected.shape or not np.allclose(goals, expected, atol=1e-8):
        raise ValueError("Isaac scene poses are inconsistent with its asset bundle and fragment order")
    table_z = float(scene["scene_config"]["table_z"])
    if not np.isfinite(table_z):
        raise ValueError("Isaac scene table height must be finite")
    return initial, goals, table_z, parts[index].id


def _isaac_parts(manifest_path, asset_path=None):
    scene = None
    if manifest_path.name == "scene_manifest.json":
        scene = _load_manifest(manifest_path)
        if "scene_id" in scene:
            scene = _verified_manifest(manifest_path, "scene_id")
        if asset_path is None:
            asset_path = Path(scene["asset_path"])
            if not asset_path.is_absolute():
                asset_path = manifest_path.parent / asset_path
        asset_path = Path(asset_path).resolve()
        if asset_path.is_dir():
            asset_path /= "asset_manifest.json"
    elif asset_path is not None:
        raise ValueError("asset_path override only applies to an Isaac scene")
    else:
        asset_path = manifest_path

    manifest = _verified_manifest(asset_path, "bundle_hash")
    if manifest.get("units") != "m":
        raise ValueError("Isaac asset bundle must be expressed in meters")
    if scene is not None and manifest["bundle_hash"] != scene["asset_bundle_hash"]:
        raise ValueError("Isaac scene references a different asset bundle hash")
    root = asset_path.parent
    artifacts = {name: _verified_file(root, name, expected)
                 for name, expected in manifest["artifacts"].items()}
    rows = manifest["fragments"]
    _validate_ids([row["id"] for row in rows])
    parts = []
    for row in rows:
        name = row["mesh"]
        with np.load(BytesIO(artifacts[name][1]), allow_pickle=False) as arrays:
            vertices, faces = _validate_arrays(arrays["vertices"], arrays["faces"], name)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        quality = _audit(mesh, name)
        if np.linalg.norm(mesh.center_mass) > 1e-7:
            raise ValueError(f"{name}: Isaac fragment frame is not centered at its mass")
        mass, inertia = _mass_inertia(row["mass_kg"], row["inertia_kg_m2"], name)
        parts.append(Fragment(row["id"], Path(), vertices, faces, mass, inertia,
                              _validate_transform(row["T_A_F"], name), quality))
    provenance = {
        "format": "isaac_scene" if scene is not None else "isaac_asset",
        "isaac_bundle_hash": manifest["bundle_hash"],
        "meters_per_unit": manifest.get("scale_decision", {}).get("scale"),
        "density_kg_m3": manifest.get("material", {}).get("density"),
        "isaac_material": manifest.get("material", {}),
        "files": manifest.get("source", []),
        "isaac_geometry_diagnostics": manifest.get("diagnostics", []),
    }
    if "source_manifest.json" in artifacts:
        provenance["source_manifest"] = json.loads(artifacts["source_manifest.json"][1])
    legacy = None
    if scene is not None:
        provenance.update(isaac_scene_id=scene.get("scene_id"),
                          isaac_seed=scene.get("seed"), isaac_anchor=scene["anchor"])
        legacy = _legacy_poses(scene, parts)
    return parts, provenance, legacy


def _points(vertices, transform):
    return vertices @ transform[:3, :3].T + transform[:3, 3]


def _choose_anchor(parts, requested_id):
    points = [_points(part.vertices, part.T_A_F) for part in parts]
    bottom = min(vertices[:, 2].min() for vertices in points)
    scores = []
    for part, vertices in zip(parts, points, strict=True):
        if vertices[:, 2].min() > bottom + 1e-6:
            continue
        triangles = vertices[part.faces]
        a = triangles[:, 1] - triangles[:, 0]
        b = triangles[:, 2] - triangles[:, 0]
        area = np.maximum(0, -(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2)
        height = triangles[:, :, 2].max(axis=1) - bottom
        if part.id == requested_id:
            return requested_id
        scores.append((area[height <= 1e-6].sum(), area[height <= .0005].sum(), part.mass, -part.id))
    if requested_id is not None:
        raise ValueError("the requested anchor does not touch the assembly bottom")
    return -max(scores)[-1]


def convert(source, output, *, meters_per_unit=None, max_extent_m=.18, density=1000.,
            anchor_id=None, prefix=None, asset_path=None, _released_only=False, _min_volume_fraction=None):
    """Convert a Breaking Bad pattern or a legacy Isaac manifest to an independent bundle."""
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if output == RAW_TREE or RAW_TREE in output.parents or (source.is_dir() and source in output.parents):
        raise ValueError("output must be outside the immutable source and raw dataset tree")
    if output.exists():
        raise FileExistsError(output)
    manifest_path = _find_isaac_manifest(source)
    legacy = None
    if manifest_path:
        if meters_per_unit is not None or prefix is not None or max_extent_m != .18 or density != 1000.:
            raise ValueError("Isaac imports preserve the original metric scale and mass properties")
        parts, provenance, legacy = _isaac_parts(manifest_path, asset_path)
    else:
        if asset_path is not None:
            raise ValueError("asset_path override only applies to an Isaac scene")
        parts, provenance = _raw_parts(
            source, prefix, meters_per_unit, max_extent_m, density, released_only=_released_only,
            min_volume_fraction=_min_volume_fraction,
        )
    if legacy is not None:
        initial, goals, table_z, legacy_anchor = legacy
        if anchor_id is not None and anchor_id != legacy_anchor:
            raise ValueError("a recorded Isaac scene preserves its fixed anchor")
        anchor_id = legacy_anchor
    else:
        if anchor_id is not None and (type(anchor_id) is not int or anchor_id not in {part.id for part in parts}):
            raise ValueError("anchor ID is absent from the source fragments")
        anchor_id = _choose_anchor(parts, anchor_id)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".assemblybench-", dir=output.parent))
    try:
        rows = []
        for part in parts:
            path = staging / f"piece_{part.id}.obj"
            _write_obj(path, part.vertices, part.faces)
            rows.append({
                "id": part.id, "mesh": path.name, "sha256": _digest(path.read_bytes()),
                "mass_kg": part.mass, "inertia_kg_m2": part.inertia.tolist(),
                "T_A_F": part.T_A_F.tolist(), "quality": part.quality,
            })
        manifest = {
            "version": 1, "units": "m", "anchor_id": anchor_id,
            "fragments": rows, "provenance": provenance,
        }
        if legacy is not None:
            manifest["legacy"] = {"initial": initial.tolist(), "goals": goals.tolist(), "table_z": table_z}
        manifest["bundle_hash"] = _content_hash(manifest)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return load_bundle(output)


def convert_released(
    source, output, *, prefix, meters_per_unit=None, max_extent_m=.18, density=1000., anchor_id=None,
    min_volume_fraction=DEFAULT_MIN_VOLUME_FRACTION,
):
    """Import a fracture directly from a released Breaking Bad compressed ZIP."""
    source = Path(source)
    if not source.is_file() or source.suffix.lower() != ".zip":
        raise ValueError("Benchmark conversion requires a released Breaking Bad compressed ZIP")
    if not np.isfinite(min_volume_fraction) or not 0 <= min_volume_fraction < 1:
        raise ValueError("Minimum volume fraction must be finite and in [0, 1)")
    return convert(
        source, output, prefix=prefix, meters_per_unit=meters_per_unit,
        max_extent_m=max_extent_m, density=density, anchor_id=anchor_id, _released_only=True,
        _min_volume_fraction=float(min_volume_fraction),
    )


def require_released_bundle(bundle):
    """Check that benchmark assets carry their compressed release source receipt."""
    source = bundle.provenance
    prefix = source.get("prefix")
    if source.get("format") == RELEASE_FORMAT and isinstance(prefix, str) and prefix:
        model = str(PurePosixPath(prefix).parent)
        expected = {
            f"{model}/compressed_mesh.obj", f"{model}/compressed_data.npz", f"{prefix}/compressed_fracture.npy",
        }
        members = source.get("archive_members")
        if isinstance(members, dict) and members.keys() == expected and all(
            isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) for sha in members.values()
        ):
            receipt = source.get("volume_filter")
            ids = [fragment.id for fragment in bundle.fragments]
            if not isinstance(receipt, dict) or receipt.get("fragment_ids") != ids:
                raise ValueError("Missing or inconsistent volume-filter receipt. Use convert to reimport the release")
            return
    raise ValueError("Benchmark episodes require a bundle imported from the released Breaking Bad compressed ZIP")


def load_bundle(path):
    """Open an AssemblyBench directory or manifest and verify every fragment hash."""
    path = Path(path).resolve()
    if path.is_dir():
        path /= MANIFEST
    manifest = _verified_manifest(path, "bundle_hash")
    if manifest["version"] != 1 or manifest["units"] != "m":
        raise ValueError("unsupported AssemblyBench bundle format")
    rows = manifest["fragments"]
    ids = [row["id"] for row in rows]
    _validate_ids(ids)
    anchor_id = manifest["anchor_id"]
    if type(anchor_id) is not int or anchor_id not in ids:
        raise ValueError("invalid fixed anchor ID")
    fragments = []
    for row in rows:
        file, data = _verified_file(path.parent, row["mesh"], row["sha256"])
        vertices, faces = _read_obj(data, file)
        mass, inertia = _mass_inertia(row["mass_kg"], row["inertia_kg_m2"], file)
        fragments.append(Fragment(row["id"], file, vertices, faces, mass, inertia,
                                  _validate_transform(row["T_A_F"], file), row["quality"]))
    legacy = manifest.get("legacy", {})
    initial = goals = table_z = None
    if legacy:
        initial = np.stack([_validate_transform(m, "realized pose") for m in legacy["initial"]])
        goals = np.stack([_validate_transform(m, "goal pose") for m in legacy["goals"]])
        table_z = float(legacy["table_z"])
        if len(initial) != len(fragments) or len(goals) != len(fragments) or not np.isfinite(table_z):
            raise ValueError("invalid legacy poses or table height")
    return Bundle(path.parent, tuple(fragments), anchor_id, manifest["provenance"], manifest["bundle_hash"],
                  initial, goals, table_z)


def _yaw(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1)))


def _stable_candidates(part):
    mesh = trimesh.Trimesh(part.vertices, part.faces, process=False)
    transforms, weights = mesh.compute_stable_poses(sigma=0, n_samples=1, threshold=.005)
    return transforms[np.argsort(-weights)[:6]]


def _stage_piece(part, candidates, arrangement, occupied, placement_rng, pose_rng):
    gap = .01
    sites = None
    if arrangement == "organized":
        xs = np.linspace(WORKSPACE_MIN[0], WORKSPACE_MAX[0], 11)
        ys = np.linspace(WORKSPACE_MIN[1], WORKSPACE_MAX[1], 13)
        sites = placement_rng.permutation(np.array(np.meshgrid(xs, ys)).reshape(2, -1).T)
    for attempt in range(600):
        pose = candidates[pose_rng.integers(len(candidates))].copy()
        rotation = _yaw(pose_rng.uniform(-np.pi, np.pi))
        pose[:3, :] = rotation @ pose[:3, :]
        rotated = _points(part.vertices, pose)
        lo, hi = rotated.min(axis=0), rotated.max(axis=0)
        site_min = WORKSPACE_MIN - lo[:2]
        site_max = WORKSPACE_MAX - hi[:2]
        if np.any(site_min >= site_max):
            continue
        xy = placement_rng.uniform(site_min, site_max) if sites is None else sites[attempt % len(sites)]
        if np.any(xy < site_min) or np.any(xy > site_max):
            continue
        rect = np.stack((lo[:2] + xy, hi[:2] + xy))
        if all(np.any(rect[1] + gap <= other[0]) or np.any(other[1] + gap <= rect[0]) for other in occupied):
            pose[:3, 3] += (*xy, TABLE_Z + .0005 - lo[2])
            return pose, rect
    raise ValueError(f"piece_{part.id}: no separated tabletop placement in bounded search")


def layout(bundle, seed, *, replay=False, arrangement="scattered", support_pose_limit=6):
    """Return world-frame initial and GT poses in bundle fragment order."""
    if arrangement not in ("scattered", "organized"):
        raise ValueError("arrangement must be scattered or organized")
    anchor_index = next(index for index, part in enumerate(bundle.fragments) if part.id == bundle.anchor_id)
    if replay:
        if bundle.legacy_initial is None:
            raise ValueError("exact replay requires an Isaac scene import")
        offset = np.array((ISAAC_X_OFFSET, 0., TABLE_Z - bundle.legacy_table_z))
        initial, goals = bundle.legacy_initial.copy(), bundle.legacy_goals.copy()
        initial[:, :3, 3] += offset
        goals[:, :3, 3] += offset
        return initial, goals

    target_seed, placement_seed, pose_seed = np.random.SeedSequence(seed).spawn(3)
    target_rng = np.random.default_rng(target_seed)
    placement_rng = np.random.default_rng(placement_seed)
    pose_rng = np.random.default_rng(pose_seed)
    parts = bundle.fragments
    assembled = np.concatenate([_points(part.vertices, part.T_A_F) for part in parts])
    world = np.eye(4)
    # Preserve the source-upright convention. Randomize around vertical only.
    if bundle.provenance.get("format") != "isaac_scene":
        world[:3, :3] = _yaw(target_rng.uniform(-.22, .22))
    rotated = _points(assembled, world)
    lower, upper = rotated.min(axis=0), rotated.max(axis=0)
    extent = upper[:2] - lower[:2]
    if np.any(extent >= WORKSPACE_MAX - WORKSPACE_MIN):
        raise LayoutError("assembled target exceeds the tabletop workspace")
    prefer = TARGET_XY + target_rng.uniform(-.025, .025, size=2)
    center = np.clip(prefer, WORKSPACE_MIN + extent/2, WORKSPACE_MAX - extent/2)
    translation_xy = center - (upper[:2] + lower[:2]) / 2
    world[:3, 3] = (*translation_xy, TABLE_Z - lower[2])
    goals = np.stack([world @ part.T_A_F for part in parts])
    initial = goals.copy()
    occupied = [np.stack((world[:2, 3] + lower[:2], world[:2, 3] + upper[:2]))]
    options = [(i, _stable_candidates(part)[:support_pose_limit]) for i, part in enumerate(parts) if i != anchor_index]
    # Place larger projected footprints before small chips.
    options.sort(key=lambda row: -float(np.sort(np.ptp(parts[row[0]].vertices, axis=0))[-2:].prod()))
    for index, candidates in options:
        if not len(candidates):
            raise ValueError(f"piece_{parts[index].id}: could not find a stable support orientation")
    for _ in range(12):
        trial_occupied = occupied.copy()
        try:
            for index, candidates in options:
                initial[index], box = _stage_piece(
                    parts[index], candidates, arrangement, trial_occupied, placement_rng, pose_rng,
                )
                trial_occupied.append(box)
        except ValueError as error:
            failure = error
        else:
            return initial, goals
    raise LayoutError(f"no valid layout after 12 tabletop placement attempts ({failure})") from failure
