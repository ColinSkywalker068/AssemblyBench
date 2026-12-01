import mujoco
import numpy as np
import pytest
import trimesh

from assemblybench.assets import convert
from assemblybench.control import WristTarget
from assemblybench.environment import Environment, EnvironmentConfig
from assemblybench.robot_assets import robot_asset_root
from assemblybench.scene import with_reset_keyframe


def test_native_environment_reset_and_synchronized_cartesian_step(tmp_path):
    if not (robot_asset_root() / "hand" / "right_hand.xml").is_file():
        pytest.skip("Install the pinned EFE robot assets to run the physics integration test")
    source = tmp_path / "raw"
    source.mkdir()
    for fragment, offset in ((4, 0.), (12, .04)):
        mesh = trimesh.creation.box(extents=[.04, .05, .035])
        mesh.apply_translation([offset, 0, .0175])
        mesh.export(source / f"piece_{fragment}.obj")
    bundle = convert(source, tmp_path / "bundle", meters_per_unit=1., anchor_id=4)

    config = EnvironmentConfig(seed=11, max_steps=2, privileged=True, warmup_s=0)
    with pytest.raises(ValueError, match="released Breaking Bad"):
        Environment(bundle, config=config)
    with Environment.for_validation(bundle, config=config) as env:
        first, info = env.reset()
        assert info["contact_counts"]["table"] > 0
        assert info["settle_stable_duration_s"] >= 2.
        for fragment in bundle.fragments:
            assert info["settle_load_ratio"][fragment.id] == pytest.approx(1., abs=.2)
        assert info["settle_physics_steps"] > 0
        assert not info["contact_counts"]["robot"]
        assert env.model.nu == 58 and env.model.neq == 1
        assert env.model.nmocap == 0 and not env.data.eq_active.any()
        workshop = env.model.body("workshop_decor").id
        decor_geoms = env.model.geom_bodyid == workshop
        assert {env.model.geom(i).name for i in np.flatnonzero(decor_geoms)} == {
            "workshop_back_wall", "workshop_side_wall", "workshop_back_baseboard", "workshop_side_baseboard",
        }
        assert not np.any(env.model.geom_contype[decor_geoms] | env.model.geom_conaffinity[decor_geoms])
        assert env.model.body_mass[workshop] == 0.
        assert env.model.material(int(env.model.geom("tabletop").matid[0])).name == "stone_worktop"
        assert env.model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        assert first["joint_position"].shape == (58,)
        assert first["actuator_effort"].shape == (58,)
        assert len(first["cameras"]) >= 3
        assert set(first["fragments"]["ids"]) == {4, 12}
        state, _ = env.reset()
        np.testing.assert_array_equal(state["joint_position"], first["joint_position"])
        np.testing.assert_array_equal(state["fragments"]["pose"], first["fragments"]["pose"])

        exported_model = mujoco.MjModel.from_xml_string(with_reset_keyframe(env.xml, env.data))
        exported_data = mujoco.MjData(exported_model)
        key = exported_model.key("episode_start").id
        mujoco.mj_resetDataKeyframe(exported_model, exported_data, key)
        np.testing.assert_array_equal(exported_data.qpos, env.data.qpos)
        np.testing.assert_array_equal(exported_data.ctrl, env.data.ctrl)

        wrists = {
            side: WristTarget(pose[:3] + [.008, 0., 0.], pose[3:])
            for side, pose in state["wrist_pose"].items()
        }
        hands = {side: np.full(22, .1) for side in ("left", "right")}
        observation, reward, terminated, truncated, info = env.step_cartesian(wrists, hands)
        assert all(result["converged"] for result in info["ik"].values())
        assert observation["time_s"] == pytest.approx(.02)
        assert not terminated and not truncated and reward == 0.
        _, _, _, truncated, _ = env.step(env.data.ctrl)
        assert truncated
        with pytest.raises(RuntimeError, match="reset"):
            env.step(env.data.ctrl)

    public = EnvironmentConfig(seed=11, max_steps=1)
    with Environment.for_validation(bundle, config=public) as env:
        observation, info = env.reset()
        assert "fragments" not in observation
        assert not {"assembly", "active_welds", "terminal_checks", "dwell_s"} & set(info)
        with pytest.raises(PermissionError, match="privileged"):
            env.attachment_events()
