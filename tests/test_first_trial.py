"""Evaluation budgets and the private terminal record of the standard sidecar."""
import json
import threading

import numpy as np
import pytest
import trimesh

from assemblybench.assets import convert
from assemblybench.environment import Environment, EnvironmentConfig
from assemblybench.robot_assets import robot_asset_root
from assemblybench.standard.session import EpisodeClosed
from assemblybench.trial.server import TrialSession


@pytest.fixture(scope="module")
def diagnostic_bundle(tmp_path_factory):
    if not (robot_asset_root() / "hand/right_hand.xml").is_file():
        pytest.skip("Install pinned robot assets")
    directory = tmp_path_factory.mktemp("trial")
    raw = directory / "raw"
    raw.mkdir()
    for index, x in enumerate((0., .04)):
        mesh = trimesh.creation.box(extents=(.04, .05, .035))
        mesh.apply_translation((x, 0, .0175))
        mesh.export(raw / f"piece_{index}.obj")
    return convert(raw, directory / "bundle", meters_per_unit=1.)


def hold(session, seconds=.02):
    return session.submit({"type": "joint_position", "interpolate": "hold", "seconds": seconds,
                           "cameras": [], "video": "none"}, {})[0]


def make_env(bundle):
    config = EnvironmentConfig(seed=11, max_steps=None, terminate_on_success=False, width=96, height=72)
    return Environment.for_validation(bundle, config=config)


def test_budget_frozen_resets_and_final_private_record(tmp_path, diagnostic_bundle):
    with make_env(diagnostic_bundle) as env:
        session = TrialSession(env, tmp_path, threading.Event(), resets=1, video=False)
        assert session.spec["budget"]["wall_clock_s"] == 3600
        assert session.spec["budget"]["steps"] is None
        source = env.data.qpos.copy()
        assert hold(session)["control_steps"] == 1
        assert session.reset({"cameras": []})[0]["resets_left"] == 0
        np.testing.assert_array_equal(env.data.qpos, source)
        with pytest.raises(EpisodeClosed):
            session.reset({"cameras": []})
        assert session.status()["control_steps"] == 0
        assert session.status()["control_steps_total"] == 1
        assert hold(session)["control_steps_total"] == 2
        response = session.finish()
        assert response["reason"] == "finished"
        assert "success" not in response and "partial_progress" not in response
        assert session.status()["resets_left"] == 0
        with pytest.raises(EpisodeClosed):
            hold(session)
    final = json.loads((tmp_path / "final.json").read_text())
    assert final["infra_error"] == 0 and final["finalized"] and not final["success"]
    assert final["graded_by"] == "live" and final["ended_by"] == "finish"
    assert final["control_steps"] == 1 and final["control_steps_total"] == 2 and final["resets"] == 1
    assert len(final["episodes"]) == 2
    assert final["partial_progress"]["largest_correctly_connected_subassembly"]["size"] == 1
    with np.load(tmp_path / "trajectory.npz") as trajectory:
        assert trajectory["joint_position"].shape == (2, 58)
        assert trajectory["target"].shape == (2, 58)
        np.testing.assert_allclose(trajectory["time_s"], [0., .02])
    assert (tmp_path / "episodes/000/trajectory.npz").is_file()
    assert (tmp_path / "capture_done").is_file()


def test_session_end_grades_physics_and_keeps_verdict_private(tmp_path, diagnostic_bundle):
    stopped = threading.Event()
    with make_env(diagnostic_bundle) as env:
        session = TrialSession(env, tmp_path, stopped, video=False)
        assert session.status()["resets_left"] == 20
        # Trusted fixture setup to exercise the existing attachment and scorer.
        env._initialize(env._goals)
        response = hold(session, 1.)
        assert not response["done"] and "success" not in response
        assert not (tmp_path / "final.json").exists()
        stopped.set()
        session.complete("timeout")
    final = json.loads((tmp_path / "final.json").read_text())
    assert final["success"] and final["ended_by"] == "session_end"
    assert final["partial_progress"]["largest_correctly_connected_subassembly"]["size"] == 2
    assert final["partial_progress"]["interfaces"][0]["correct"]
    assert final["episodes"][0]["attachment_events"][0]["event"] == "attached"
