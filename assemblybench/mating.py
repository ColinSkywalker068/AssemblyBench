"""Private mating evidence from original, complementary triangle patches."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from rtree import index
from scipy.spatial import cKDTree
import trimesh


@dataclass(frozen=True)
class MatingConfig:
    """Offline interface discovery settings, expressed in SI units."""

    plane_tolerance_m: float = 2e-6
    opposing_normal_cos: float = .999
    minimum_area_m2: float = 2e-6
    patch_samples: int = 128

    def __post_init__(self):
        if not (np.isfinite(self.plane_tolerance_m) and self.plane_tolerance_m > 0
                and np.isfinite(self.minimum_area_m2) and self.minimum_area_m2 > 0
                and 0 < self.opposing_normal_cos <= 1
                and type(self.patch_samples) is int and self.patch_samples >= 8):
            raise ValueError("Invalid mating inference configuration")


@dataclass(frozen=True)
class MatingMeasurement:
    eligible: bool
    coverage: float
    max_penetration_m: float
    native_patch_contacts: int
    max_gap_m: float


@dataclass(frozen=True)
class MatingPair:
    """Verified positive-area interface, ordered by fragment ID."""

    ids: tuple[int, int]
    relative: np.ndarray
    area_m2: float
    left_points: np.ndarray
    right_points: np.ndarray
    left_normals: np.ndarray
    right_normals: np.ndarray
    left_tree: cKDTree
    right_tree: cKDTree

    def measure(
        self, left_pose, right_pose, contact_points=None, *, gap_m=.001,
        max_penetration_m=.002, min_coverage=.35,
    ):
        """Check both sides of the fracture without using GT as a motion target.

        Coverage is the area-weighted fraction of corresponding patch samples
        within gap_m at the achieved transforms. This conservative proximity
        gate can pass even when native SDF contact search misses a shallow
        contact. The signed projections detect closing into either solid.
        """
        delta = _points(self.right_points, right_pose) - _points(self.left_points, left_pose)
        distance = np.linalg.norm(delta, axis=1)
        left_normal = self.left_normals @ left_pose[:3, :3].T
        right_normal = self.right_normals @ right_pose[:3, :3].T
        left_clearance = np.einsum("ij,ij->i", delta, left_normal)
        right_clearance = -np.einsum("ij,ij->i", delta, right_normal)
        penetration = float(max(0., -left_clearance.min(), -right_clearance.min()))
        gap = float(max(0., left_clearance.max(), right_clearance.max()))
        coverage = float(np.count_nonzero(distance <= gap_m) / len(distance))
        native = 0
        if contact_points is not None and len(contact_points):
            points = np.asarray(contact_points, dtype=float)
            left_local = (points - left_pose[:3, 3]) @ left_pose[:3, :3]
            right_local = (points - right_pose[:3, 3]) @ right_pose[:3, :3]
            # This count is diagnostic only. The spawn density is finite, so
            # lack of a nearby witness never rejects a native contact.
            radius = max(.004, gap_m)
            native = int(np.count_nonzero(
                (self.left_tree.query(left_local)[0] <= radius)
                & (self.right_tree.query(right_local)[0] <= radius)
            ))
        return MatingMeasurement(
            coverage >= min_coverage and penetration <= max_penetration_m, coverage,
            penetration, native, gap,
        )


def _points(points, t):
    return points @ t[:3, :3].T + t[:3, 3]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _clip(first, second, normal, eps):
    """Clip two triangles in their common plane.

    This is the positive-area interface construction used by Assembly Sim's
    task-layer targets. Each patch retains both fragments' frame coordinates.
    """
    axis = first[1] - first[0]
    axis /= np.linalg.norm(axis)
    basis = np.asarray([axis, np.cross(normal, axis)])
    origin = first[0]
    subject = list((first - origin) @ basis.T)
    clip = (second - origin) @ basis.T
    if _cross(clip[1] - clip[0], clip[2] - clip[0]) < 0:
        clip = clip[::-1]
    for i in range(3):
        a, b = clip[i], clip[(i + 1) % 3]
        direction = b - a
        output = []
        for start, end in zip(subject, subject[1:] + subject[:1], strict=True):
            start_distance = _cross(direction, start - a)
            end_distance = _cross(direction, end - a)
            start_inside = start_distance >= -eps
            end_inside = end_distance >= -eps
            if start_inside != end_inside:
                denominator = start_distance - end_distance
                fraction = np.clip(start_distance / denominator, 0., 1.)
                output.append(start + fraction * (end - start))
            if end_inside:
                output.append(end)
        if len(output) < 3:
            return np.empty((0, 3))
        subject = output
    return origin + np.asarray(subject) @ basis


def _triangle_areas(triangles):
    edges = triangles[:, 1:] - triangles[:, :1]
    return np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2


def _triangulate(polygon, area_epsilon):
    if len(polygon) < 3:
        return np.empty((0, 3, 3))
    if len(polygon) == 3:
        triangle = polygon[None]
    else:
        triangle = np.stack((
            np.broadcast_to(polygon[0], (len(polygon) - 2, 3)),
            polygon[1:-1],
            polygon[2:],
        ), axis=1)
    return triangle[_triangle_areas(triangle) > area_epsilon]


@dataclass
class _Surface:
    fragment: object
    triangles: np.ndarray
    normals: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    tree: index.Index


def _surface(fragment):
    coordinates = _points(fragment.vertices, fragment.T_A_F)
    triangles = coordinates[fragment.faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = cross / np.linalg.norm(cross, axis=1)[:, None]
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    properties = index.Property()
    properties.dimension = 3
    tree = index.Index(((i, tuple(np.r_[a, b]), None) for i, (a, b) in enumerate(zip(lower, upper))),
                       properties=properties)
    return _Surface(fragment, triangles, normals, lower, upper, tree)


def _interface(left, right, config, claims):
    tolerance = config.plane_tolerance_m
    bounds = np.r_[left.lower.min(axis=0) - tolerance, left.upper.max(axis=0) + tolerance]
    if not right.tree.count(tuple(bounds)):
        return None

    a_points, b_points, a_normals, b_normals = [], [], [], []
    left_id, right_id = left.fragment.id, right.fragment.id
    pair = (left_id, right_id)
    disputed = set()
    epsilon = tolerance**2
    indices = left.tree.intersection(tuple(np.r_[
        right.lower.min(axis=0) - tolerance, right.upper.max(axis=0) + tolerance
    ]))
    for a in indices:
        normal = left.normals[a]
        tri = left.triangles[a]
        candidates = np.fromiter(right.tree.intersection(tuple(np.r_[
            left.lower[a] - tolerance, left.upper[a] + tolerance
        ])), dtype=int)
        opposed = candidates[right.normals[candidates] @ normal <= -config.opposing_normal_cos]
        planes = np.abs((right.triangles[opposed] - tri[0]) @ normal).max(axis=1)
        for b in opposed[planes <= tolerance]:
            other = right.triangles[b]
            other_normal = right.normals[b]
            clipped = _triangulate(_clip(tri, other, normal, epsilon), epsilon)
            if not len(clipped):
                continue
            offset = (clipped - other[0]) @ other_normal
            projected = clipped - offset[..., None] * other_normal
            a_points.extend(clipped)
            b_points.extend(projected)
            a_normals.extend([normal] * len(clipped))
            b_normals.extend([other_normal] * len(clipped))
            for key, patches in (((left_id, a), clipped), ((right_id, int(b)), projected)):
                prior = claims[key]
                for previous, previous_patches in prior.items():
                    if previous == pair:
                        continue
                    if any(_triangle_areas(_triangulate(_clip(p, q, normal, epsilon), epsilon)).sum() > epsilon
                           for p in patches for q in previous_patches):
                        disputed.update((previous, pair))
                prior[pair].extend(patches)
    if not a_points:
        return None
    return np.asarray(a_points), np.asarray(b_points), np.asarray(a_normals), np.asarray(b_normals), disputed


def _make_pair(left, right, rows, config):
    triangle_left, triangle_right, normal_left, normal_right, _ = rows
    cumulative = np.cumsum(_triangle_areas(triangle_left))
    area = float(cumulative[-1])
    if area < config.minimum_area_m2:
        return None
    # Systematic area sampling ensures a positive-size portion of the
    # interface contributes even under strongly nonuniform tessellation.
    count = config.patch_samples
    face = np.searchsorted(cumulative, (np.arange(count) + .5) * area / count)
    rng = np.random.default_rng(17)
    u = np.sqrt(rng.uniform(size=count))
    v = rng.uniform(size=count)
    barycentric = np.column_stack([1 - u, u * (1 - v), u * v])
    a_points = np.einsum("ni,nij->nj", barycentric, triangle_left[face])
    b_points = np.einsum("ni,nij->nj", barycentric, triangle_right[face])
    lf, rf = left.fragment.T_A_F, right.fragment.T_A_F
    relative = np.linalg.inv(lf) @ rf
    a_points = _points(a_points, np.linalg.inv(lf))
    b_points = _points(b_points, np.linalg.inv(rf))
    a_normals, b_normals = normal_left[face] @ lf[:3, :3], normal_right[face] @ rf[:3, :3]
    for array in (relative, a_points, b_points, a_normals, b_normals):
        array.flags.writeable = False
    return MatingPair((left.fragment.id, right.fragment.id), relative, area,
                      a_points, b_points, a_normals, b_normals,
                      cKDTree(a_points), cKDTree(b_points))


def infer_mates(bundle, config=None):
    """Discover sequence-independent interfaces from complementary GT geometry.

    Edge and vertex touches do not qualify. Ambiguous portions shared by
    multiple owners fail closed for the implicated pairs. Open gaps larger than
    the coplanarity tolerance carry no evidence of an intended mate.
    """
    config = config or MatingConfig()
    claims = defaultdict(lambda: defaultdict(list))
    surfaces = tuple(_surface(fragment) for fragment in sorted(bundle.fragments, key=lambda item: item.id))
    pairs, disputed = [], set()
    try:
        for left, right in combinations(surfaces, 2):
            rows = _interface(left, right, config, claims)
            if rows is None:
                continue
            disputed.update(rows[-1])
            pair = _make_pair(left, right, rows, config)
            if pair:
                pairs.append(pair)
    finally:
        for surface in surfaces:
            surface.tree.close()
    return tuple(pair for pair in pairs if pair.ids not in disputed)


def audit_goal_geometry(bundle, pairs, *, samples=192):
    """Quantify sampled signed clearance of all original mesh pairs at GT.

    A finite deterministic probe is evidence about its samples, not a proof of
    global intersection freedom. Positive penetration here means inside the
    corresponding original triangle solid rather than inside an SDF octree.
    """
    meshes = {
        part.id: trimesh.Trimesh(vertices=part.vertices, faces=part.faces, process=False)
        for part in bundle.fragments
    }
    samples_by_id = {key: trimesh.sample.sample_surface(mesh, samples, seed=47)[0] for key, mesh in meshes.items()}
    mates = {pair.ids: pair for pair in pairs}
    result = []
    for left, right in combinations(sorted(bundle.fragments, key=lambda part: part.id), 2):
        ids = (left.id, right.id)
        points_left = samples_by_id[left.id]
        points_right = samples_by_id[right.id]
        if pair := mates.get(ids):
            points_left = np.vstack((points_left, pair.left_points))
            points_right = np.vstack((points_right, pair.right_points))
        relative = np.linalg.inv(left.T_A_F) @ right.T_A_F
        points_on_left = _points(points_right, relative)
        points_on_right = _points(points_left, np.linalg.inv(relative))
        left_distance = trimesh.proximity.signed_distance(meshes[left.id], points_on_left)
        right_distance = trimesh.proximity.signed_distance(meshes[right.id], points_on_right)
        signed = np.r_[left_distance, right_distance]
        result.append({
            "ids": ids,
            "sample_count": len(signed),
            "maximum_triangle_penetration_m": float(max(0., signed.max())),
            "minimum_sampled_surface_distance_m": float(np.abs(signed).min()),
            "mating_area_m2": pair.area_m2 if pair else 0.,
        })
    return result
