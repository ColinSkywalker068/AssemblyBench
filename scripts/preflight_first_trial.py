#!/usr/bin/env python3
"""Exercise a disposable mug episode before starting a fresh Harbor trial."""
import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys

import numpy as np
import requests

from assemblybench._efe.standard.mcp.mcp_client import McpClient
from assemblybench.standard.client import Robot
from assemblybench.trial.geometry import export_geometry


@contextmanager
def sidecar(bundle, output):
    defaults = {**os.environ, "MUJOCO_GL": "osmesa", "LP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    args = [sys.executable, "-m", "assemblybench.trial.server", str(bundle), "--port", "0", "--output", str(output)]
    with output.with_suffix(".log").open("w") as log:
        with subprocess.Popen(args, env=defaults, text=True, stdout=subprocess.PIPE, stderr=log) as process:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(process.stdout, selectors.EVENT_READ)
                    if not ready.select(60):
                        raise RuntimeError("The preflight sidecar did not become ready")
                line = process.stdout.readline()
                if "listening on http://" not in line:
                    raise RuntimeError(f"Sidecar failed to start. See {log.name}")
                yield Robot(line.strip().split()[-1], timeout=10), process
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGUSR1)
                    try:
                        process.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        raise


def verify(bundle, evidence):
    evidence.mkdir(mode=0o700, parents=True)
    geometry = export_geometry(bundle, evidence / "public_geometry")
    finished = evidence / "finish"
    with sidecar(bundle, finished) as (robot, _):
        spec = robot.spec()
        assert spec["protocol"] == "eai-standard/3.0"
        assert spec["control_hz"] == 50 and spec["max_chunk_s"] == 10
        assert spec["budget"]["reset"] == 20 and spec["budget"]["wall_clock_s"] == 3600
        assert spec["budget"]["steps"] is None
        assert spec["action_types"]["joint_position"]["dim"] == 58
        cameras = list(spec["cameras"])
        initial = robot.get_obs(cameras=cameras, depth=True)
        assert all(initial.last_depth[camera].shape == (480, 640) for camera in cameras)
        assert initial.meta["control_steps"] == 0 and initial.meta["resets_left"] == 20
        initial.save(str(evidence / "initial_rgbd"))
        q = initial.group("joint_target", now=True)
        run = robot.submit("joint_position", q, dt=.04, cameras=[], video="none")
        assert run.meta["control_steps"] == 2 and run.meta["time_left_s"] > 0
        command = [sys.executable, "-m", "assemblybench.standard.mcp", "--base", robot.base,
                   "--workspace", str(evidence / "disposable-mcp")]
        with closing(McpClient(cmd=command)) as mcp:
            assert mcp.call("observe", cameras=[], video="none")["meta"]["control_steps"] == 2
            restored = mcp.call("reset", cameras=[], video="none")["meta"]
            assert restored["resets_left"] == 19 and restored["control_steps"] == 0
            assert restored["control_steps_total"] == 2
        frozen = robot.get_obs(cameras=[], video="none")
        np.testing.assert_array_equal(frozen.group("joint_pos", now=True), initial.group("joint_pos", now=True))
        bad_link = requests.post(robot.base + "/kinematics", json={"op": "fk", "q": q.tolist(),
                                                                  "links": ["fragment_0"]}, timeout=10)
        assert bad_link.status_code == 400
        for route in ("/state", "/success", "/data/final.json", "/assembly", "/detach", "/operations/1"):
            assert requests.get(robot.base + route, timeout=10).status_code == 404
        assert robot.status()["control_steps"] == 0
        second = robot.hold(.04, cameras=[], video="none")
        assert second.meta["control_steps"] == 2 and not (finished / "final.json").exists()
        reply = robot.finish()
        assert reply["reason"] == "finished" and "success" not in reply
    final = json.loads((finished / "final.json").read_text())
    assert final["graded_by"] == "live" and final["finalized"] and final["video"]
    assert len(final["episodes"]) == 2 and final["control_steps_total"] == 4
    assert final["ended_by"] == "finish" and not final["infra_error"]

    cutoff = evidence / "collect"
    with sidecar(bundle, cutoff) as (robot, process):
        assert robot.hold(.02, cameras=[], video="none").meta["control_steps"] == 1
        process.send_signal(signal.SIGUSR1)
        assert process.wait(timeout=90) == 0
    collected = json.loads((cutoff / "final.json").read_text())
    assert collected["ended_by"] == "session_end" and collected["control_steps"] == 1
    assert collected["finalized"] and (cutoff / "capture_done").is_file()
    return {"geometry": geometry, "rpc_boundary": "passed", "frozen_reset": "passed",
            "sdk_and_mcp_shared_episode": "passed", "finish_and_harbor_collection_signal": "passed",
            "agent_model_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    receipt = verify(args.bundle, args.evidence)
    result = json.dumps(receipt, indent=2) + "\n"
    (args.evidence / "preflight.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
