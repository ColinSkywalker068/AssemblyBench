from contextlib import closing
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
import pytest
import requests
import trimesh


def mcp_command(base, workspace):
    return [sys.executable, "-m", "assemblybench.standard.mcp", "--base", base, "--workspace", str(workspace)]


def test_standard_mcp_lists_efe_tools_without_contacting_service(tmp_path):
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    process = subprocess.run(
        mcp_command("http://127.0.0.1:1", tmp_path),
        input="".join(json.dumps(message) + "\n" for message in messages),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert process.returncode == 0, process.stderr
    initialized, listed = (json.loads(line)["result"] for line in process.stdout.splitlines())
    assert initialized["serverInfo"]["name"] == "efe-robot"
    assert initialized["protocolVersion"] == "2025-06-18"
    tools = {tool["name"]: tool["inputSchema"] for tool in listed["tools"]}
    assert set(tools) == {"spec", "observe", "submit", "reset", "kinematics", "finish"}
    assert "last_s" in tools["observe"]["properties"]
    assert {"seconds", "actions_file"} <= tools["submit"]["properties"].keys()
    assert "at" not in tools["submit"]["properties"]


@pytest.fixture
def standard_robot(tmp_path):
    from assemblybench.assets import convert_released
    from assemblybench.robot_assets import robot_asset_root
    from assemblybench.standard.client import Robot
    from test_assets import make_released_archive, make_source

    if not (robot_asset_root() / "hand" / "right_hand.xml").is_file():
        pytest.skip("Install the pinned robot assets")
    source = make_source(tmp_path / "source")
    meshes = [trimesh.load(path, process=False) for path in sorted(source.glob("*.obj"))]
    archive = tmp_path / "official.zip"
    prefix = make_released_archive(archive, meshes)
    bundle = convert_released(archive, tmp_path / "bundle", prefix=prefix)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "assemblybench.standard.server", str(bundle.path), "--host", "127.0.0.1",
               "--port", str(port), "--seed", "9"]
    env = {**os.environ, "MUJOCO_GL": "osmesa", "LP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    log = tmp_path / "server.log"
    with log.open("wb") as output, subprocess.Popen(command, env=env, stdout=output, stderr=output) as server:
        try:
            deadline = time.monotonic() + 20
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    if requests.get(f"{base}/spec", timeout=1).ok:
                        break
                except (requests.ConnectionError, requests.Timeout):
                    pass
                time.sleep(.1)
            else:
                pytest.fail(f"AssemblyBench HTTP service startup failed:\n{log.read_text()}")
            yield Robot(base, timeout=5)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()


def test_mcp_and_python_share_the_episode(standard_robot, tmp_path):
    from assemblybench._efe.standard.mcp.mcp_client import McpClient
    from assemblybench.standard.client import EpisodeOver

    robot = standard_robot
    workspace = tmp_path / "mcp-workspace"
    with closing(McpClient(cmd=mcp_command(robot.base, workspace))) as mcp:
        spec = robot.spec()
        persisted_spec = Path(mcp.call("spec")["spec_file"])
        assert persisted_spec.parent == workspace / "obs"
        assert json.loads(persisted_spec.read_text()) == spec

        dt = spec["control_dt"]
        assert robot.hold(dt, cameras=[], video="none").meta["control_steps"] == 1
        expected = robot.get_obs(cameras=["table"], video="none")
        observation = mcp.call("observe", cameras=["table"], video="none")
        assert observation["meta"]["control_steps"] == 1
        assert observation["meta"]["proprio"] == expected.meta["proprio"]
        image = observation["parts"]["last/table"]
        assert Path(image["file"]).parent == workspace / "obs"
        assert Path(image["image"]).is_file()
        np.testing.assert_array_equal(np.load(image["file"]), expected.last["table"])

        start, count, _ = spec["proprio_groups"]["joint_pos"]
        q = expected.meta["proprio"]["now"][start:start + count]
        fk = mcp.call("kinematics", body={"op": "fk", "q": q, "links": ["left_wrist"]})
        assert fk["poses"] == robot.fk(q, ["left_wrist"])["poses"]

        chunk = mcp.call("submit", type="joint_position", interpolate="hold", seconds=dt, cameras=[], video="none")
        assert chunk["step"]["duration_s"] == pytest.approx(dt)
        assert robot.status()["control_steps"] == 2

        start, count, _ = spec["proprio_groups"]["joint_target"]
        target = np.array(expected.meta["proprio"]["now"][start:start + count])
        target[0] += .01
        np.save(workspace / "actions.npy", target[None, :])
        command = mcp.call("submit", type="joint_position", actions_file="actions.npy", cameras=[], video="none")
        assert command["meta"]["executed_rows"] == 1
        changed = robot.get_obs(cameras=[]).meta
        assert changed["control_steps"] == 3
        np.testing.assert_allclose(changed["proprio"]["now"][start:start + count], target)

        reset = mcp.call("reset", cameras=[])
        assert reset["meta"]["episode"] == robot.status()["episode"] == 1
        assert robot.status()["control_steps"] == 0
        assert mcp.call("finish")["reason"] == "finished"
        assert robot.status()["done"]
        with pytest.raises(EpisodeOver):
            robot.get_obs(cameras=[])
