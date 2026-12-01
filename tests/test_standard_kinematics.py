import json

import mujoco
import numpy as np
import pytest
import trimesh

from assemblybench.assets import convert
from assemblybench.environment import Environment, EnvironmentConfig
from assemblybench.robot_assets import robot_asset_root
from assemblybench.standard.kinematics import RobotKinematics


@pytest.fixture(scope="module", params=["sharpa", "wuji"])
def environment(request, tmp_path_factory):
    hand = request.param
    assets = robot_asset_root()
    if not (assets / "tianji" / "manifest.json").is_file():
        pytest.skip("Pinned Marvin assets unavailable")
    if hand == "wuji" and not (assets / "wuji_v2_2" / "manifest.json").is_file():
        pytest.skip("Pinned Wuji assets unavailable")
    path = tmp_path_factory.mktemp("standard-kinematics")
    source = path / "raw"
    source.mkdir()
    for fragment, x in ((4, 0.), (12, .04)):
        mesh = trimesh.creation.box(extents=[.04, .05, .035])
        mesh.apply_translation([x, 0., .0175])
        mesh.export(source / f"piece_{fragment}.obj")
    bundle = convert(source, path / "bundle", meters_per_unit=1., anchor_id=4)
    with Environment.for_validation(bundle, config=EnvironmentConfig(hand=hand)) as env:
        yield env


def test_standard_fk_in_actuator_order_and_robot_frames(environment):
    env = environment
    kin = RobotKinematics(env)
    model = env.model
    joint_ids = model.actuator_trnid[:, 0]
    assert kin.spec["joint_names"] == [model.joint(int(i)).name for i in joint_ids]
    assert kin.spec["tcp_frames"] == ["left_wrist", "right_wrist"]
    home = env.rig.home_targets(model)
    home[0] += .12
    result = kin.query({"op": "fk", "q": home.tolist()})
    assert result["ok"] and result["frame"] == "world"
    assert set(result["poses"]) == set(kin.spec["links"])
    assert "fragment_4" not in result["poses"]
    np.testing.assert_allclose(result["poses"]["base_link"], [.14, 0, .10, 1, 0, 0, 0])
    reference = mujoco.MjData(model)
    reference.qpos[model.jnt_qposadr[joint_ids]] = home
    mujoco.mj_kinematics(model, reference)
    for side in ("left", "right"):
        frame = f"{side}_wrist"
        site_id = model.site(frame).id
        np.testing.assert_allclose(result["poses"][frame][:3], reference.site_xpos[site_id])
        assert kin.tcp_spec[frame]["parent_link"] == f"{side}_hand_mount"
        np.testing.assert_array_equal(kin.tcp_spec[frame]["link_T_frame"], np.eye(4))
    left_index = "left_index_fingertip" if env.config.hand == "sharpa" else "l_wuji_l_index_finger_tip"
    np.testing.assert_allclose(
        result["poses"]["left_index_fingertip"][:3], reference.site_xpos[model.site(left_index).id],
    )
    json.dumps(result, allow_nan=False)


def test_standard_ik_uses_seed_and_leaves_live_state_untouched(environment):
    env = environment
    kin = RobotKinematics(env)
    home = env.rig.home_targets(env.model)
    goal = home.copy()
    goal[0] += .04
    target = kin.query({"op": "fk", "q": goal.tolist(), "links": ["left_wrist"]})["poses"]
    seed = home.copy()
    seed[13] -= .06
    left_hand = env.action_layout["fingers"]["left"]
    seed[left_hand] = env.action_bounds[left_hand].mean(axis=1)

    result = kin.query({"op": "ik", "targets": target, "seed": seed.tolist()})
    assert result["ok"]
    assert result["error"]["left_wrist"]["pos_m"] <= kin.spec["ik"]["tol_pos_m"]
    assert result["error"]["left_wrist"]["rot_rad"] <= kin.spec["ik"]["tol_rot_rad"]
    np.testing.assert_array_equal(result["q"][7:], seed[7:])
    actual = kin.query({"op": "fk", "q": result["q"], "links": ["left_wrist"]})["poses"]["left_wrist"]
    assert np.linalg.norm(np.subtract(actual[:3], target["left_wrist"][:3])) < .002
    expected = kin.query({"op": "ik", "targets": target, "seed": home.tolist()})
    env.data.qpos[:] = env.model.qpos0
    env.data.ctrl[:] = goal
    env.data.time = 5.
    integration = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(env.model, integration))
    mujoco.mj_getState(env.model, env.data, before, integration)
    assert kin.query({"op": "ik", "targets": target}) == expected
    after = np.empty_like(before)
    mujoco.mj_getState(env.model, env.data, after, integration)
    np.testing.assert_array_equal(after, before)


def test_standard_ik_solves_both_wrists(environment):
    kin = RobotKinematics(environment)
    home = environment.rig.home_targets(environment.model)
    goal = home.copy()
    goal[[0, 7]] += [.04, .05]
    targets = kin.forward(goal, ["left_wrist", "right_wrist"])
    result = kin.solve(targets, home, tol_pos_m=.002, tol_rot_rad=.035, max_iters=100)
    assert result["ok"]
    actual = kin.forward(result["q"], targets)
    for frame, pose in targets.items():
        assert np.linalg.norm(np.subtract(actual[frame][:3], pose[:3])) <= .002
    np.testing.assert_array_equal(result["q"][14:], home[14:])


def test_standard_kinematics_rejects_malformed_requests_and_reports_unreachable(environment):
    kin = RobotKinematics(environment)
    q = environment.rig.home_targets(environment.model).tolist()
    with pytest.raises(ValueError):
        kin.query({"op": "fk", "q": q, "links": ["fragment_4"]})
    with pytest.raises(ValueError):
        kin.query({"op": "fk", "q": q, "base_pose": [0, 0, 0, 1, 0, 0, 0]})
    with pytest.raises(ValueError):
        kin.query({"op": "ik", "targets": {"left_wrist": [0, 0, 0, 0, 0, 0, 0]}})
    with pytest.raises(ValueError):
        kin.query({"op": "ik", "targets": {"left_wrist": [0, 0, 0, 1, 0, 0, 0]}, "max_iters": []})
    for invalid in (q[:-1] + [True], q[:-1] + ["0.5"], [q]):
        with pytest.raises(ValueError, match="finite numbers"):
            kin.query({"op": "fk", "q": invalid})
    with pytest.raises(ValueError, match="max_iters"):
        kin.query({"op": "ik", "targets": {"left_wrist": [0, 0, 0, 1, 0, 0, 0]}, "max_iters": 2.5})
    result = kin.query({"op": "ik", "targets": {"right_wrist": [10, 0, 0, 1, 0, 0, 0]}, "max_iters": 2})
    assert result["ok"] is False
    assert result["error"]["right_wrist"]["pos_m"] > 1.
    json.dumps(result, allow_nan=False)


def test_standard_kinematics_handles_large_finite_ik_inputs(environment):
    kin = RobotKinematics(environment)
    home = environment.rig.home_targets(environment.model).tolist()
    target = kin.query({"op": "fk", "q": home, "links": ["left_wrist"]})["poses"]["left_wrist"]
    scaled_pose = target[:3] + [component * 1e308 for component in target[3:]]
    result = kin.query({"op": "ik", "targets": {"left_wrist": scaled_pose}})
    assert result["ok"]
    assert result["q"] == home

    result = kin.query({"op": "ik", "targets": {"left_wrist": [1e308, 0, 0, 1, 0, 0, 0]}})
    assert result["ok"] is False
    json.dumps(result, allow_nan=False)
