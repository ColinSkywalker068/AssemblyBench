"""Mesh-derived MuJoCo SDF collision setup and read-only diagnostics."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


DEFAULT_INITPOINTS = 80
DEFAULT_ITERATIONS = 20
DEFAULT_FRICTION = (0.85, 0.005, 0.0001)


def configure_sdf(option, *, initpoints=DEFAULT_INITPOINTS, iterations=DEFAULT_ITERATIONS):
    """Set native collision search effort. This does not change the octree."""
    for name, count in (("sdf_initpoints", initpoints), ("sdf_iterations", iterations)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError(f"{name} must be a positive integer")
        option.set(name, str(count))


def _numbers(values):
    return " ".join(f"{value:.17g}" for value in values)


def append_fragment_geoms(asset, body, fragment_id, mesh_path, rgba, *, friction=DEFAULT_FRICTION):
    """Add the same full-resolution mesh as an SDF collider and a visual geom."""
    mesh_name = f"fragment_mesh_{fragment_id}"
    ET.SubElement(
        asset, "mesh", name=mesh_name, file=str(Path(mesh_path).resolve(strict=True)),
        inertia="exact",
    )
    ET.SubElement(
        body, "geom", name=f"fragment_sdf_{fragment_id}", type="sdf", mesh=mesh_name,
        group="3", rgba="0 0 0 0", contype="1", conaffinity="1", condim="4",
        friction=_numbers(friction),
    )
    ET.SubElement(
        body, "geom", name=f"fragment_visual_{fragment_id}", type="mesh", mesh=mesh_name,
        group="0", rgba=_numbers(rgba), contype="0", conaffinity="0", mass="0",
    )


def _mesh_id(model, fragment_id):
    collider = model.geom(f"fragment_sdf_{fragment_id}").id
    name = f"fragment_mesh_{fragment_id}"
    mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, name)
    if (
        model.geom_type[collider] != mujoco.mjtGeom.mjGEOM_SDF
        or model.geom_plugin[collider] != -1
        or mesh < 0
        or model.geom_dataid[collider] != mesh
        or model.mesh_octadr[mesh] < 0
        or model.mesh_octnum[mesh] == 0
    ):
        raise ValueError(f"fragment {fragment_id} is missing its native mesh SDF")
    return mesh, collider


def verify_compiled(model, fragment_ids):
    """Require a native octree and separate, noncolliding visual for every fragment."""
    for fragment_id in fragment_ids:
        mesh, collider = _mesh_id(model, fragment_id)
        visual = model.geom(f"fragment_visual_{fragment_id}").id
        if (
            not (model.geom_contype[collider] or model.geom_conaffinity[collider])
            or model.geom_type[visual] != mujoco.mjtGeom.mjGEOM_MESH
            or model.geom_dataid[visual] != mesh
            or model.geom_contype[visual]
            or model.geom_conaffinity[visual]
        ):
            raise ValueError(f"fragment {fragment_id} has invalid SDF or visual geometry")
        if (
            model.geom_bodyid[collider] != model.geom_bodyid[visual]
            or not np.allclose(model.geom_pos[collider], model.geom_pos[visual], atol=1e-12, rtol=0)
            or not np.isclose(abs(model.geom_quat[collider] @ model.geom_quat[visual]), 1., atol=1e-12, rtol=0)
        ):
            raise ValueError(f"fragment {fragment_id} has a displaced visual geom")


def native_distance(model, fragment_id, points):
    """Read the compiled octree in the original mesh frame, positive outside.

    Reproduces MuJoCo's trilinear interpolation and root-box extension. Node
    children are relative to the mesh's octree offset in the global arrays.
    """
    mesh, _ = _mesh_id(model, fragment_id)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be finite N-by-3 coordinates")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.mesh_quat[mesh])
    local = (points - model.mesh_pos[mesh]) @ rotation.reshape(3, 3)
    start = int(model.mesh_octadr[mesh])
    root = model.oct_aabb[start]
    projected = np.clip(local, root[:3] - root[3:], root[:3] + root[3:])
    outside = np.linalg.norm(local - projected, axis=1)

    node = np.full(len(points), start, dtype=np.int64)
    octants = np.array((1, 2, 4))
    for _ in range(int(model.oct_depth.max()) + 1):
        key = (projected >= model.oct_aabb[node, :3]) @ octants
        child = model.oct_child[node, key]
        visiting = child >= 0
        if not visiting.any():
            break
        node[visiting] = start + child[visiting]

    cells = model.oct_aabb[node]
    unit = (projected - cells[:, :3] + cells[:, 3:]) / (2 * cells[:, 3:])
    corners = np.arange(8)[:, None] & octants != 0
    weights = np.where(corners, unit[:, None, :], 1 - unit[:, None, :]).prod(axis=2)
    return (weights * model.oct_coeff[node]).sum(axis=1) + outside


def _stats(errors):
    return {"p50": float(np.median(errors)), "p95": float(np.quantile(errors, .95)),
            "max": float(np.max(errors))}


def quality_report(model, fragment_id, vertices, faces, *, samples=256, seed=0):
    """Compare native octree values to triangle distances on and near the surface.

    Reference signed distances use trimesh's closest point and containment query
    on the original closed mesh. These bounded samples characterize approximation
    error without changing the source vertices or certifying all mating contacts.
    """
    import trimesh

    if samples < 1:
        raise ValueError("quality report needs at least one sample")
    mesh_id, _ = _mesh_id(model, fragment_id)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError("SDF quality requires a closed, consistently outward source mesh")
    surface, face_ids = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    rng = np.random.default_rng(seed)
    normals = mesh.face_normals[face_ids]
    offsets = np.array((-.003, -.001, -.00025, .00025, .001, .003))
    near = (surface[None, :, :] + offsets[:, None, None] * normals).reshape(-1, 3)
    uniform = rng.uniform(mesh.bounds[0], mesh.bounds[1], size=(samples, 3))
    reference = trimesh.proximity.ProximityQuery(mesh)
    exact = -reference.signed_distance(near)
    native = native_distance(model, fragment_id, near)
    sign_mask = np.abs(exact) >= .0001
    start = int(model.mesh_octadr[mesh_id])
    count = int(model.mesh_octnum[mesh_id])
    by_offset = {}
    for offset, gt, estimate in zip(
        offsets, exact.reshape(len(offsets), -1), native.reshape(len(offsets), -1),
    ):
        mask = np.abs(gt) >= .0001
        by_offset[f"{offset:+.5f}"] = {
            "abs_error_m": _stats(np.abs(gt - estimate)),
            "tested": int(mask.sum()),
            "sign_mismatches": int(np.count_nonzero((gt[mask] < 0) != (estimate[mask] < 0))),
        }
    return {
        "fragment_id": int(fragment_id),
        "octree_nodes": count,
        "octree_max_depth": int(model.oct_depth[start:start + count].max()),
        "samples_per_stratum": int(samples),
        "surface_abs_error_m": _stats(np.abs(native_distance(model, fragment_id, surface))),
        "near_surface_abs_error_m": _stats(np.abs(native - exact)),
        "near_surface_tested": int(np.count_nonzero(sign_mask)),
        "near_surface_sign_mismatches": int(np.count_nonzero(
            (native[sign_mask] < 0) != (exact[sign_mask] < 0),
        )),
        "near_surface_by_normal_offset_m": by_offset,
        "uniform_aabb_abs_error_m": _stats(np.abs(
            native_distance(model, fragment_id, uniform) + reference.signed_distance(uniform),
        )),
    }
