"""Regression tests for quantitative physics evidence."""

import numpy as np
import trimesh

from assemblybench.assets import convert
from assemblybench.validation.physics import (
    contact_kind,
    drop_trial,
    geometric_pair_clearance,
)


def calibration_bundle(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for fragment_id, x in ((0, -.025), (2, .025)):
        mesh = trimesh.creation.box(extents=(.05, .04, .035))
        mesh.apply_translation((x, 0, .0175))
        mesh.export(source / f"piece_{fragment_id}.obj")
    return convert(source, tmp_path / "bundle", meters_per_unit=1., anchor_id=0)


def test_exact_mesh_clearance_distinguishes_gt_contact_from_penetration(tmp_path):
    bundle = calibration_bundle(tmp_path)
    left, right = bundle.fragments
    exact = geometric_pair_clearance(left, right, left.T_A_F, right.T_A_F, samples=96)
    assert exact["sampled_minimum_surface_distance_m"] < 1e-9
    assert exact["sampled_penetrating_points"] == 0
    overlap = right.T_A_F.copy()
    overlap[0, 3] -= .001
    displaced = geometric_pair_clearance(left, right, left.T_A_F, overlap, samples=96)
    assert displaced["sampled_penetrating_points"] > 0
    assert .00095 < displaced["sampled_maximum_penetration_m"] < .00105


def test_dynamic_table_impact_detected_and_remains_supported(tmp_path):
    fragment = calibration_bundle(tmp_path).fragments[1]
    result = drop_trial(fragment, np.eye(3), speed_m_s=.65, seconds=.45)
    assert result["first_contact_s"] is not None
    assert result["tunneled"] is False
    assert result["max_native_penetration_m"] < .005
    assert abs(result["settled_lowest_vertex_mean_m"]) < .004
    assert result["warning_counts"] == 0


def test_pair_classification_distinguishes_cross_arm_hand_and_self():
    assert contact_kind("left_arm", "right_arm") == "arm_arm"
    assert contact_kind("left_hand", "right_hand") == "hand_hand"
    assert contact_kind("left_hand", "left_arm") == "robot_self"
    assert contact_kind("left_hand", "fragment") == "fragment_finger"
    assert contact_kind("table", "fragment") == "fragment_table"
    assert contact_kind("fragment", "fragment") == "fragment_fragment"


def test_audited_paths_require_complete_witnesses():
    from assemblybench.validation.fixture import audited_paths

    witness = {"choice": 4, "verdict": "accepted", "outward_direction": [0, 0, 1], "insertion_distance_m": .05}
    data = {
        "orders": [{"order": [4], "accepted_prefix": [4]}, {"order": [6], "accepted_prefix": []}],
        "transitions": {"4": [witness], "6": []},
    }
    assert audited_paths(data) == {(4,): ((4, (0., 0., 1.), .05),)}


def test_native_robot_collision_sweep_detects_arms_hands_and_self():
    import pytest
    from assemblybench.robot_assets import robot_asset_root
    from assemblybench.validation.physics import _robot_probe

    if not (robot_asset_root() / "tianji" / "manifest.json").is_file():
        pytest.skip("Install the pinned robot asset manifests to run this screen")
    result = _robot_probe(500, 42)
    assert result["home"] == []
    for collision in ("arm_arm", "hand_hand", "robot_self"):
        assert result["samples_with_contact"][collision] > 0
        assert result["worst"][collision]["distance_m"] < 0


def test_local_historical_mug_force_witness():
    import json
    import os
    from pathlib import Path

    import pytest

    from assemblybench.assets import layout, load_bundle
    from assemblybench.validation.fixture import audited_paths, run_fixture

    if os.environ.get("ASSEMBLYBENCH_VALIDATE_HISTORICAL") != "1":
        pytest.skip("Set ASSEMBLYBENCH_VALIDATE_HISTORICAL=1 to replay the original Maxwell assets")
    persistent = Path("/local_data/yz11445")
    bundle_path = persistent / "datasets/generated/AssemblyBench/mug_187859_legacy"
    audit_path = (
        persistent / "experiments/assembly_bench/astra_sequence_four_01"
        / "187859d3c3a2fd23f54e1b6f41fdd78a/audit.json"
    )
    if not bundle_path.is_dir() or not audit_path.is_file():
        pytest.skip("The original historical mug or approach witnesses are unavailable")
    bundle = load_bundle(bundle_path)
    _, goals = layout(bundle, 42, replay=True)
    moves = audited_paths(json.loads(audit_path.read_text()))[0, 2, 3]
    result = run_fixture(bundle, goals, moves)
    assert result["physics_warnings"] == 0
    assert len(result["active_pairs"]) == 3
    assert result["released_terminal"]["accepted"]
    assert result["released_terminal"]["terminal"]["geometric_success"]
    assert result["released_terminal"]["terminal"]["physical_success"]


def test_local_recorded_robot_fingertip_trace():
    import os
    from pathlib import Path

    import pytest

    from assemblybench.assets import load_bundle
    from assemblybench.validation.physics import _fingertip_trace

    if os.environ.get("ASSEMBLYBENCH_VALIDATE_HISTORICAL") != "1":
        pytest.skip("Set ASSEMBLYBENCH_VALIDATE_HISTORICAL=1 to replay original robot actions")
    persistent = Path("/local_data/yz11445")
    bundle_path = persistent / "datasets/generated/AssemblyBench/mug_187859_legacy"
    trace_path = persistent / "experiments/AssemblyBench/robot_validation/fingertip_contact.actions.npy"
    if not bundle_path.is_dir() or not trace_path.is_file():
        pytest.skip("The original historical mug or action trace is unavailable")
    result = _fingertip_trace(load_bundle(bundle_path), trace_path)
    peak = result["maximum_force_contact_by_kind"]["fragment_finger"]
    assert "left_middle_fingertip_collision" in peak["geoms"]
    assert "fragment_sdf_0" in peak["geoms"]
    assert peak["normal_force_n"] > .01
    assert peak["distance_m"] < 0
