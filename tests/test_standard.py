"""Exercise AssemblyBench's standard session and wire contract against MuJoCo."""
import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from assemblybench.assets import convert
from assemblybench.environment import Environment, EnvironmentConfig
from assemblybench.robot_assets import robot_asset_root
from assemblybench.standard.session import StandardSession


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    if not (robot_asset_root() / "hand" / "right_hand.xml").is_file():
        pytest.skip("Install the pinned robot assets")
    root = tmp_path_factory.mktemp("standard")
    raw = root / "raw"
    raw.mkdir()
    for index, x in enumerate((0., .04)):
        mesh = trimesh.creation.box(extents=[.04, .05, .035])
        mesh.apply_translation([x, 0, .0175])
        mesh.export(raw / f"piece_{index}.obj")
    bundle = convert(raw, root / "bundle", meters_per_unit=1.)
    config = EnvironmentConfig(seed=11, max_steps=None, terminate_on_success=False, width=96, height=72)
    with Environment.for_validation(bundle, config=config) as env:
        yield StandardSession(env), env


def unpack(result):
    from assemblybench._efe.standard import rcb1, rcb_limited

    meta, parts = result
    return rcb1.decode(rcb_limited.encode_response(meta, parts))


def test_spec_rgbd_and_pure_observation(sim):
    session, env = sim
    spec = session.spec
    assert spec["protocol"] == "eai-standard/3.0"
    assert spec["action_types"]["joint_position"]["layout"] == [
        env.model.joint(int(joint)).name for joint in env.model.actuator_trnid[:, 0]
    ]
    assert spec["action_types"]["joint_position"]["dim"] == 58
    assert spec["action_types"]["ee_pose"]["dim"] == 58
    assert spec["kinematics"]["tcp_frames"] == ["left_wrist", "right_wrist"]
    assert env.model.neq > 0
    assert all(env.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SDF for geom in env._sdf_ids)
    cameras = ["table", "left_wrist_camera"]
    start = env.data.qpos.copy()
    meta, parts = unpack(session.observe({"cameras": cameras, "depth": "frames", "video": "frames"}))
    assert meta["sim_time_s"] == 0 and meta["control_steps"] == 0
    np.testing.assert_array_equal(env.data.qpos, start)
    np.testing.assert_array_equal(parts["frame_step"]["data"], [0])
    for name in cameras:
        rgb = parts[f"last/{name}"]["data"]
        dep = parts[f"last_depth/{name}"]["data"]
        assert rgb.shape == (72, 96, 3) and rgb.dtype == np.uint8
        assert dep.shape == (72, 96) and dep.dtype == np.float32
        assert np.isfinite(dep).all() and np.any(dep > 0)
        native = env.render(name)
        np.testing.assert_allclose(dep, native["depth_m"])
        np.testing.assert_allclose(meta["cameras"][name]["extrinsic_cv"], native["T_camera_world"][:3])
        np.testing.assert_allclose(meta["cameras"][name]["intrinsic_cv"], native["K"])
    assert set(parts) == {
        "proprio", "frame_step", "frame_time_s", "frames/table", "last/table",
        "extrinsic_cv/table", "last_depth/table", "depth_frames/table",
        "frames/left_wrist_camera", "last/left_wrist_camera", "extrinsic_cv/left_wrist_camera",
        "last_depth/left_wrist_camera", "depth_frames/left_wrist_camera", "cam2world_gl/left_wrist_camera",
    }
    assert {"joint_pos", "joint_vel", "joint_effort", "joint_target", "tcp_pose"} <= set(spec["proprio_groups"])
    assert {"success", "fragments", "goal_pose", "active_welds", "score"}.isdisjoint(meta)
    _, single_frame = unpack(session.observe({"cameras": ["table"], "video": "mp4"}))
    assert "frames/table" in single_frame and "video/table" not in single_frame


def test_chunks_hold_interpolation_clipping_and_history(sim):
    session, env = sim
    home = env.data.ctrl.copy()
    layout = env.action_layout
    target = home.copy()
    for side in ("left", "right"):
        target[layout["arm"][side].start] += .04
        fingers = layout["fingers"][side]
        target[fingers] = np.mean(env.action_bounds[fingers], axis=1) * .4 + home[fingers] * .6
    target[layout["fingers"]["right"].stop - 1] = 3.
    expected = np.clip(target, *env.action_bounds.T)
    meta, parts = unpack(session.submit({"type": "joint_position", "actions": [target.tolist()], "dt": .08,
                                         "interpolate": "linear", "cameras": [], "video_fps": 50, "video": "none"}, {}))
    assert meta["control_steps_chunk"] == 4 and meta["executed_rows"] == 1
    assert meta["duration_s"] == pytest.approx(.08)
    assert meta["n_clipped"] == 1 and meta["clipped"][0]["index"] == 57
    qstart, count, _ = session.spec["proprio_groups"]["joint_target"]
    recorded = parts["proprio"]["data"][:, qstart:qstart + count]
    np.testing.assert_allclose(recorded, np.linspace(home, expected, 5), atol=1e-7)
    np.testing.assert_allclose(env.data.ctrl, expected)
    assert np.linalg.norm(env.observe()["joint_position"] - home) > 0
    meta, parts = unpack(session.submit({"type": "joint_position", "interpolate": "hold", "seconds": .06,
                                         "cameras": ["left_wrist_camera"], "video": "both"}, {}))
    assert meta["hold"] and meta["executed_rows"] == 0 and meta["control_steps_chunk"] == 3
    assert parts["video/left_wrist_camera"]["data"][4:8] == b"ftyp"
    np.testing.assert_allclose(env.data.ctrl, expected)
    previous = env.data.qpos.copy()
    meta, parts = unpack(session.observe({"last_s": .2, "cameras": ["left_wrist_camera"], "depth": "last"}))
    assert meta["last_s"] > 0 and meta["control_steps"] == 7
    assert len(parts["frame_step"]["data"]) >= 2
    assert "last_depth/left_wrist_camera" in parts
    assert not np.array_equal(parts["cam2world_gl/left_wrist_camera"]["data"][0],
                              parts["cam2world_gl/left_wrist_camera"]["data"][-1])
    np.testing.assert_array_equal(previous, env.data.qpos)


def test_cartesian_and_mutation_free_failures(sim):
    session, env = sim
    old_steps = session.status()["control_steps"]
    joints = env.data.ctrl.copy()
    wrist_names = session.spec["kinematics"]["tcp_frames"]
    poses = session.kinematics.query({"op": "fk", "q": joints.tolist(), "links": wrist_names})["poses"]
    row = []
    for side, frame in zip(("left", "right"), wrist_names, strict=True):
        fingers = env.action_layout["fingers"][side]
        q = env.action_bounds[fingers, 0] * .1 + joints[fingers] * .9
        orientation = Rotation.from_rotvec([0., 0., .024]) * Rotation.from_quat(poses[frame][3:], scalar_first=True)
        row.extend([poses[frame][0] + .004, *poses[frame][1:3], *orientation.as_quat(scalar_first=True).tolist(), *q.tolist()])
    meta, _ = unpack(session.submit({"type": "ee_pose", "actions": [row], "dt": .04, "cameras": []}, {}))
    assert meta["executed_rows"] == 1 and meta["plan"][0]["ok"]
    assert meta["control_steps"] == old_steps + 2
    wrist_targets = session.kinematics.forward(env.data.ctrl, wrist_names)
    for i, frame in enumerate(wrist_names):
        offset = 0 if i == 0 else 7 + env.action_layout["fingers"]["left"].stop - env.action_layout["fingers"]["left"].start
        np.testing.assert_allclose(wrist_targets[frame][:3], row[offset:offset + 3], atol=.001)
        actual = Rotation.from_quat(wrist_targets[frame][3:], scalar_first=True)
        target = Rotation.from_quat(row[offset + 3:offset + 7], scalar_first=True)
        assert (actual * target.inv()).magnitude() < .008
    before = env.data.qpos.copy()
    old_steps = session.status()["control_steps"]
    row[0] += 10
    meta, _ = unpack(session.submit({"type": "ee_pose", "actions": [row], "cameras": []}, {}))
    assert meta["executed_rows"] == 0 and not meta["plan"][0]["ok"]
    assert session.status()["control_steps"] == old_steps
    for bad in ({"dt": .03}, {"dt": True}, {"video": "gif"}, {"cameras": ["fragment_0"]},
                {"seconds": 0}, {"actions": [[float("nan")] * 58]}, {"actions": [[True] * 58]},
                {"actions": [["0.5"] * 58]}):
        with pytest.raises(ValueError):
            session.submit({"type": "joint_position", "actions": [joints.tolist()], **bad}, {})
    with pytest.raises(ValueError, match="hold"):
        session.observe({"seconds": .02})
    with pytest.raises(ValueError, match="depth"):
        session.observe({"last_s": .1, "depth": "frames"})
    with pytest.raises(ValueError, match="include_depth"):
        session.observe({"include_depth": "true"})
    np.testing.assert_array_equal(before, env.data.qpos)
    assert session.status()["control_steps"] == old_steps
    meta, _ = unpack(session.reset({"cameras": []}))
    assert meta["episode"] == 1 and meta["control_steps"] == 0 and meta["control_steps_total"] == old_steps
    assert not session.ring.frames


def test_standard_physics_keeps_bonds_internal(sim):
    session, env = sim
    session.reset({"cameras": []})
    # Trusted fixture setup: establish the mating geometry before the public hold.
    env._initialize(env._goals)
    assert not env._attachment.active_pairs
    meta, parts = unpack(session.submit({"type": "joint_position", "interpolate": "hold", "seconds": 1.,
                                         "cameras": [], "video": "none"}, {}))
    assert env._attachment.active_pairs == ((0, 1),)
    assert env._success
    assert not meta["done"] and meta["reason"] is None
    assert {"active_welds", "success", "assembly", "fragments", "score"}.isdisjoint(meta)
    assert set(parts) == {"proprio", "frame_step", "frame_time_s"}
    assert session.submit({"type": "joint_position", "interpolate": "hold", "seconds": .02,
                           "cameras": [], "video": "none"}, {})[0]["control_steps"] == 51


def test_rcb1_action_envelope_accepts_shipped_client_dtypes():
    from assemblybench._efe.standard import rcb1
    from assemblybench.standard.server import read_body

    for dtype in (np.float32, np.float64, np.float16, np.int32):
        rows = np.array([[.02, .04]], dtype=dtype)
        frame = rcb1.encode({"type": "joint_position"}, [rcb1.array_part("actions", rows)])
        meta, parts = read_body(frame, "/submit")
        assert meta["type"] == "joint_position"
        np.testing.assert_array_equal(parts["actions"]["data"], rows)
        for damaged in (frame[:-1], frame + b"\x00"):
            with pytest.raises(ValueError, match="length"):
                read_body(damaged, "/submit")
        with pytest.raises(ValueError, match="single"):
            read_body(frame, "/observe")
    with pytest.raises(ValueError, match="real numeric"):
        read_body(rcb1.encode({}, [rcb1.array_part("actions", np.zeros((1, 2), dtype=np.complex64))]), "/submit")


def test_dense_history_respects_the_image_cap(sim, monkeypatch):
    session, _ = sim
    before = session.calls
    # Consecutive one-tick chunks can leave their endpoints at every control step.
    monkeypatch.setattr(session.ring, "frames", [(step, {}, {}, None) for step in range(151)])
    with pytest.raises(ValueError, match="max_frames_per_call"):
        session.observe({"last_s": 3., "video_fps": 50, "video": "frames"})
    assert session.calls == before
