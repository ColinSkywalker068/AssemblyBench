import json

import numpy as np
import pytest

from assemblybench.astra import run_episode
from assemblybench.astra_tools import RobotTools, parse_call


class Scene:
    def __init__(self):
        self.cameras = type("Cameras", (), {"names": ("overview", "table", "left_wrist_camera", "right_wrist_camera")})()
        self.config = type("Config", (), {"privileged": False, "width": 4, "height": 3})()
        self.action_names = tuple(f"joint_{i}" for i in range(58))
        self.action_layout = {"arm": {"left": slice(0, 7), "right": slice(7, 14)},
                              "fingers": {"left": slice(14, 36), "right": slice(36, 58)}}
        self.action_bounds = np.tile([-2., 2.], (58, 1))
        self.data = type("Data", (), {"ctrl": np.zeros(58)})()
        self.control_dt = .02
        self.steps = 0

    def observe(self, *, images):
        return {"joint_position": self.data.ctrl, "joint_velocity": np.zeros(58), "actuator_effort": np.zeros(58),
                "wrist_pose": {"left": np.array([.4, .2, 1., 1, 0, 0, 0])},
                "time_s": self.steps * .02, "fragments": {"goal_pose": "private sentinel"}}

    def reset(self, *, images):
        return self.observe(images=images), {"success": False}

    def render(self, camera, *, rgb, depth):
        frame = {"rgb": np.full((3, 4, 3), 100, dtype=np.uint8), "width": 4, "height": 3,
                 "K": np.array([[4, 0, 1], [0, 4, 1], [0, 0, 1]]), "T_world_camera": np.eye(4)}
        if depth:
            frame["depth_m"] = np.full((3, 4), 2.)
        return frame

    def step(self, action, *, images):
        self.data.ctrl[:] = action
        self.steps += 1
        return self.observe(images=False), 0., False, self.steps == 7, {"success": False}


def response(name, args, call_id="call_0", status="completed"):
    return {"status": status, "output": [{"type": "function_call", "name": name, "arguments": args, "call_id": call_id}]}


def test_tools_keep_gt_private_and_invalidate_depth_after_actions():
    env = Scene()
    tools = RobotTools(env)
    result, images = tools.call("observe", {"cameras": ["table"], "depth": True})
    assert images[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert "private sentinel" not in json.dumps(result)
    point, _ = tools.call("pixel_to_world", {"camera": "table", "pixels": [[2, 1]]})
    assert point["points_world_m"] == [[.5, 0., 2.]]
    moved, _ = tools.call("move_joints", {"left_arm": [1.] * 7, "seconds": .1})
    assert moved["steps"] == 5
    np.testing.assert_allclose(tools.actions[-1][:7], 1.)
    np.testing.assert_allclose(tools.actions[-1][7:], 0.)
    with pytest.raises(ValueError, match="depth"):
        tools.call("pixel_to_world", {"camera": "table", "pixels": [[2, 1]]})


@pytest.mark.parametrize("answer", [
    response("wait", '{"seconds": NaN}'),
    response("wait", '{"seconds": 0.1, "seconds": 1}'),
    response("wait", '{"seconds": 0.1}', status="incomplete"),
    response("shell", '{}'),
])
def test_untrusted_response_is_rejected_before_execution(answer):
    with pytest.raises(ValueError):
        parse_call(answer)


def test_model_loop_replays_images_tools_and_stops_at_physics_horizon(tmp_path):
    class Agent:
        model = "gpt-6-astra"

        def generate(self, request, label):
            assert request["parallel_tool_calls"] is False
            assert request["store"] is False
            if label == "turn_001":
                assert any(c.get("type") == "input_image" for c in request["input"][0]["content"])
                assert "private sentinel" not in json.dumps(request)
                return response("observe", '{"cameras":["table"],"depth":true}')
            assert request["input"][-2]["type"] == "function_call_output"
            assert request["input"][-1]["role"] == "user"
            return response("wait", '{"seconds":0.2}', "call_1")

    env = Scene()
    receipt = run_episode(env, Agent, tmp_path, max_turns=5)
    assert receipt["outcome"] == "step_limit"
    assert receipt["turns"] == 2
    assert np.load(tmp_path / "applied_actions.npy").shape == (7, 58)


def test_bundled_rax_stream_transport_replays_function_result(tmp_path, monkeypatch):
    from io import BytesIO
    from pathlib import Path

    from assemblybench import astra

    auth, backend = astra.subscription_backend(astra.DEFAULT_FRONTEND)
    assert Path(auth.__file__).is_relative_to(Path(astra.__file__).parent)
    MODEL = astra.MODEL
    requests = []

    def fake_open(request, timeout):
        requests.append((request.full_url, request.data))
        assert request.get_header("Authorization") == "Bearer transport-test-only"
        if request.full_url.endswith("/models"):
            return BytesIO(json.dumps({"models": [{"slug": MODEL}]}).encode())
        wire = json.loads(request.data)
        tools = wire["input"][0]
        assert tools["type"] == "additional_tools"
        assert tools["role"] == "developer"
        assert {tool["name"] for tool in tools["tools"]} >= {"move_joints", "move_wrists", "observe"}
        assert not wire["store"] and wire["stream"] and not wire["parallel_tool_calls"]
        assert wire["include"] == ["reasoning.encrypted_content"]
        if len(requests) == 2:
            answer = response("move_joints", '{"left_arm":[0.1,0,0,0,0,0,0],"seconds":0.1}', "run")
        else:
            assert wire["input"][-1]["type"] == "function_call_output"
            assert json.loads(wire["input"][-1]["output"])["steps"] == 5
            answer = response("finish_episode", '{"summary":"test complete"}', "end")
        answer.update(model=MODEL, usage={"input_tokens": 5, "output_tokens": 2})
        sse = "data: " + json.dumps({"type": "response.completed", "response": answer}) + "\n\n"
        return BytesIO(sse.encode())

    monkeypatch.setattr(auth, "access_token", lambda _: "transport-test-only")
    monkeypatch.setattr(auth, "open_official", fake_open)
    agent = backend.SubscriptionAgent(tmp_path / "unused-profile.json", tmp_path / "api", accept_no_output_cap=True)
    receipt = run_episode(Scene(), lambda: agent, tmp_path, max_turns=3)
    assert receipt["outcome"] == "agent_finished"
    assert receipt["steps"] == 5
    assert [url.rsplit("/", 1)[-1] for url, _ in requests] == ["models", "responses", "responses"]
    assert json.loads((tmp_path / "decisions.json").read_text())[1]["usage"]["output_tokens"] == 2
    for log in (tmp_path / "api").glob("*.json"):
        assert "transport-test-only" not in log.read_text()


def test_duplicate_call_id_does_not_repeat_a_motion(tmp_path):
    class Agent:
        model = "gpt-6-astra"

        def generate(self, request, label):
            return response("wait", '{"seconds":0.1}', "same")

    env = Scene()
    with pytest.raises(ValueError, match="Duplicate function call"):
        run_episode(env, Agent, tmp_path, max_turns=3)
    assert env.steps == 5
    assert json.loads((tmp_path / "episode.json").read_text())["outcome"] == "error"


def test_repeated_bad_arguments_get_correlated_rejections_and_stop(tmp_path):
    class Agent:
        model = "gpt-6-astra"

        def generate(self, request, label):
            if label != "turn_001":
                rejected = request["input"][-1]
                assert rejected["type"] == "function_call_output"
                assert json.loads(rejected["output"])["executed"] is False
            return response("move_wrists", '{"left":{"xyz":[1e308,0,0]}}', label)

    env = Scene()
    receipt = run_episode(env, Agent, tmp_path, max_turns=10)
    assert receipt["outcome"] == "invalid_tool_call_limit"
    assert receipt["turns"] == receipt["rejected_calls"] == 3
    assert receipt["steps"] == env.steps == 0


def test_last_observation_survives_turn_limit(tmp_path):
    class Agent:
        model = "gpt-6-astra"

        def generate(self, request, label):
            return response("observe", '{"cameras":["table"]}')

    run_episode(Scene(), Agent, tmp_path, max_turns=1)
    history = json.loads((tmp_path / "conversation.json").read_text())
    assert any(item["type"] == "input_image" for item in history[-1]["content"])
    assert np.load(tmp_path / "applied_actions.npy").shape == (0, 58)
