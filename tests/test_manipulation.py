from pathlib import Path

import pytest

from assemblybench.validation.manipulation import replay, summarize


def _frame(stage, *, clearance=0., right=False, left=False, opposition=-.9, table=0.):
    return {
        "stage": stage,
        "min_vertex_clearance_m": clearance,
        "hands_normal_force_N": {
            side: {f"{side}_thumb_pad": .2, f"{side}_index_pad": .3} if touched else {}
            for side, touched in (("right", right), ("left", left))
        },
        "thumb_finger_normal_cosine": {"left": opposition, "right": opposition},
        "wrist_relative_positions": {"right": [0., 0., 0.]},
        "table_normal_force_N": table,
        "max_native_penetration_m": 0.,
        "quaternion_wxyz": [1., 0., 0., 0.],
    }


def test_motion_grading_needs_opposition_and_lift_before_release():
    rows = [_frame("lift", clearance=.1, right=True, opposition=.9)] * 30
    rows += [_frame("release", table=.4)] * 30
    result = summarize(rows, .02)
    assert not result["grasp"]
    assert not result["lift"]
    assert not result["release"]


def test_manipulation_requires_continuous_second_hand_hold():
    rows = [_frame("lift", clearance=.05, right=True)] * 20
    rows += [_frame("transfer", clearance=.05, right=True, left=True)] * 4
    rows += [_frame("transfer", clearance=.04)] * 3
    rows += [_frame("transfer", clearance=.04, left=True)] * 20
    assert not summarize(rows, .02)["handover"]
    assert summarize(rows[:24] + rows[27:], .02)["handover"]


def test_released_mug_grasp_trace_is_physical():
    workspace = Path("/local_data/yz11445")
    bundle = workspace / "datasets/generated/AssemblyBench/mug_b88bcf_fractured_65"
    trace = workspace / "experiments/AssemblyBench/reversible/manipulation/grasp_lift_rotate_release.npz"
    if not bundle.is_dir() or not trace.is_file():
        pytest.skip("Released mug and archived manipulation actions are Maxwell validation artifacts")
    report = replay(bundle, trace)
    metrics = report["summary"]
    assert metrics["grasp"] and metrics["lift"] and metrics["rotate"] and metrics["release"]
    assert metrics["peak_mesh_clearance_m"] > .05
    assert metrics["held_relative_position_span_m"] < .005
    assert not metrics["handover"]
