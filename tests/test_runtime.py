import numpy as np
import pytest

from assemblybench.control import position_targets
from assemblybench.evaluation import AssemblyCriteria, evaluate_assembly
from assemblybench.observation import camera_intrinsics


def test_position_targets_clip_without_mutating_request():
    bounds = np.array([[-1, 1], [0, 1]])
    request = np.array([3, -2])
    applied = position_targets(request, bounds)
    np.testing.assert_array_equal(applied, [1, 0])
    np.testing.assert_array_equal(request, [3, -2])
    with pytest.raises(ValueError, match="finite"):
        position_targets([0, np.nan], bounds)
    with pytest.raises(ValueError, match="shape"):
        position_targets([0], bounds)


def test_camera_intrinsics_use_pixel_center_indexing():
    expected = [[240, 0, 319.5], [0, 240, 239.5], [0, 0, 1]]
    np.testing.assert_allclose(camera_intrinsics(640, 480, 90), expected)


def test_evaluation_separates_supported_and_released_assemblies():
    goal = np.repeat(np.eye(4)[None], 3, axis=0)
    goal[1:, 0, 3] = [.02, .04]
    velocities = np.zeros((3, 6))
    ids = (10, 20, 30)
    criteria = AssemblyCriteria()

    assert evaluate_assembly(ids, 10, goal, goal, velocities, [(10, 20), (20, 30)], [], criteria)["at_goal"]
    assert not evaluate_assembly(ids, 10, goal, goal, velocities, [(20, 30)], [], criteria)["at_goal"]
    supported = evaluate_assembly(ids, 10, goal, goal, velocities, [(10, 20), (20, 30)], [30], criteria)
    assert supported["at_goal"]
    assert not supported["released_at_goal"]
    released = AssemblyCriteria(require_release=True)
    assert not evaluate_assembly(ids, 10, goal, goal, velocities, [(10, 20), (20, 30)], [30], released)["at_goal"]
    misplaced = goal.copy()
    misplaced[1, 2, 3] += .02
    score = evaluate_assembly(ids, 10, misplaced, goal, velocities, [(10, 20), (20, 30)], [], criteria)
    assert not score["at_goal"]
    assert score["matched_fraction"] == .5


def test_global_geometry_is_independent_of_stability_of_locally_achieved_welds():
    ids = tuple(range(6))
    goals = np.repeat(np.eye(4)[None], len(ids), axis=0)
    goals[:, 0, 3] = np.arange(len(ids)) * .04
    achieved = goals.copy()
    achieved[:, 0, 3] += np.arange(len(ids)) * .001
    criteria = AssemblyCriteria()
    velocity = np.zeros((len(ids), 6))
    welds = {(left, right): (0., 0.) for left, right in zip(ids[:-1], ids[1:], strict=True)}
    wrong = evaluate_assembly(ids, 0, achieved, goals, velocity, [], [], criteria, weld_residuals=welds)
    assert wrong["physical_success"]
    assert not wrong["geometric_success"] and not wrong["at_goal"]
    unbonded = evaluate_assembly(ids, 0, goals, goals, velocity, [], [], criteria, weld_residuals={})
    assert unbonded["geometric_success"] and not unbonded["physical_success"]
    correct = evaluate_assembly(ids, 0, goals, goals, velocity, [], [], criteria, weld_residuals=welds)
    assert correct["at_goal"]


def test_terminal_dwell_uses_elapsed_physics_time_and_resets_on_interrupt():
    from types import SimpleNamespace

    from assemblybench.environment import Environment

    env = Environment.__new__(Environment)
    env.data = SimpleNamespace(time=0.)
    env.criteria = AssemblyCriteria(dwell_s=.01)
    env._success_since = {}
    score = {
        "at_goal": True, "released_at_goal": True, "geometric_success": True,
        "physical_success": True, "robot_contact_fragment_ids": [],
    }
    env._evaluate = lambda: score

    env._sample_success()
    env.data.time = .008
    env._sample_success()
    assert not env._passed_dwell("joint")
    score["at_goal"] = False
    env.data.time = .01
    env._sample_success()
    score["at_goal"] = True
    env.data.time = .012
    env._sample_success()
    assert env._passed_dwell("geometric")
    assert not env._passed_dwell("joint")
    env.data.time = .022
    env._sample_success()
    assert env._passed_dwell("joint")
