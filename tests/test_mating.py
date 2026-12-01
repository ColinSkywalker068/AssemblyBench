import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from assemblybench.assets import convert
from assemblybench.mating import infer_mates


def _bundle(tmp_path, boxes):
    source = tmp_path / "raw"
    source.mkdir()
    for identifier, (center, subdivide) in enumerate(boxes):
        mesh = trimesh.creation.box(extents=[.04, .04, .04])
        if subdivide:
            mesh = mesh.subdivide()
        mesh.apply_translation(center)
        mesh.export(source / f"piece_{identifier}.obj")
    return convert(source, tmp_path / "bundle", meters_per_unit=1., anchor_id=0)


def test_unequally_tessellated_mating_faces_require_area(tmp_path):
    bundle = _bundle(tmp_path, [([0, 0, .02], False), ([.04, 0, .02], True),
                                ([.08, .04, .02], False)])
    pair, = infer_mates(bundle)
    assert pair.ids == (0, 1)
    assert pair.area_m2 == pytest.approx(.0016)
    np.testing.assert_allclose(pair.relative[:3, 3], [.04, 0, 0], atol=1e-12)


def test_runtime_patch_gate_is_rigid_motion_invariant_and_rejects_gap(tmp_path):
    bundle = _bundle(tmp_path, [([0, 0, .02], False), ([.04, 0, .02], True)])
    pair, = infer_mates(bundle)
    world = np.eye(4)
    world[:3, :3] = Rotation.from_euler("z", 83, degrees=True).as_matrix()
    world[:3, 3] = [1., 2., -1.]
    left, right = [world @ piece.T_A_F for piece in bundle.fragments]

    result = pair.measure(left, right)
    assert result.eligible
    assert result.coverage == pytest.approx(1)
    native = np.array([[.02, 0, .02], [.03, .03, .05]]) @ world[:3, :3].T + world[:3, 3]
    assert pair.measure(left, right, contact_points=native).native_patch_contacts == 1
    right[:3, 3] += .002 * world[:3, 0]
    assert not pair.measure(left, right, gap_m=.001).eligible
    assert pair.measure(left, right, gap_m=.0025).eligible


def test_runtime_signed_probe_distinguishes_penetration_from_positive_clearance(tmp_path):
    bundle = _bundle(tmp_path, [([0, 0, .02], False), ([.04, 0, .02], False)])
    pair, = infer_mates(bundle)
    left, right = [part.T_A_F.copy() for part in bundle.fragments]
    right[0, 3] -= .0018
    result = pair.measure(left, right, gap_m=.003, max_penetration_m=.001)
    assert not result.eligible
    assert result.max_penetration_m == pytest.approx(.0018)
    assert result.max_gap_m == pytest.approx(0.)


def test_goal_triangle_probe_reports_overlap_without_mating_face(tmp_path):
    from assemblybench.mating import audit_goal_geometry

    bundle = _bundle(tmp_path, [([0, 0, .02], False), ([.039, 0, .02], False)])
    assert not infer_mates(bundle)
    report, = audit_goal_geometry(bundle, (), samples=512)
    assert report["maximum_triangle_penetration_m"] == pytest.approx(.001, abs=1e-9)
    assert report["minimum_sampled_surface_distance_m"] < 1e-9


def test_same_face_claimed_by_two_complete_solids_fails_closed(tmp_path):
    bundle = _bundle(tmp_path, [([0, 0, .02], False), ([.04, 0, .02], True),
                                ([.04, 0, .02], False)])
    assert not infer_mates(bundle)
