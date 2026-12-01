"""Serve an EFE evaluation sidecar with a private live terminal verdict."""
import argparse
from http.server import HTTPServer
import os
from pathlib import Path
import signal
from threading import Event

from assemblybench.standard.server import make_handler


# Allow MuJoCo to select the offscreen backend before the CLI imports it.
if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "osmesa")

from assemblybench.standard.session import EpisodeClosed, StandardSession
from .record import TrialRecord, TrialRing, write_json

WALL_CLOCK_S = 3600
RESET_BUDGET = 20


class RecordedEnvironment:
    """Record the real controls crossing the existing standard-mode boundary."""
    def __init__(self, env, capture, stop):
        self._env, self._capture, self._stop = env, capture, stop

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        result = self._env.reset(*args, **kwargs)
        self._capture.start(result[0])
        return result

    def step(self, action, **kwargs):
        if self._stop.is_set():
            raise RuntimeError("evaluation collection requested")
        result = self._env.step(action, **kwargs)
        self._capture.record_step(result[0])
        return result


class TrialSession(StandardSession):
    def __init__(self, env, output, stop, *, resets=RESET_BUDGET, video=True):
        self.capture = TrialRecord(output, env, video=video)
        self.reset_budget = resets
        self.stop = stop
        self.final = None
        self.cutoff_in_submit = False
        super().__init__(RecordedEnvironment(env, self.capture, stop))
        self.ring = TrialRing(self.capture)
        self.ring.configure(self.spec)
        self.spec["budget"] = {"reset": resets, "steps": None, "wall_clock_s": WALL_CLOCK_S,
                               "clock": "Wall time since the first service request. Harbor enforces the session cutoff."}
        self.spec["reset"] = "Restore the same frozen initial state. Only the final episode is graded."
        self.spec["task_text"] += " Static fragment meshes and the relative mating graph are in /opt/geometry."

    def status(self):
        status = super().status()
        status["resets_left"] = 0 if self.final is not None else self.reset_budget - self.episode
        return status

    def _meta(self, cameras, **extra):
        meta = super()._meta(cameras, **extra)
        meta["time_left_s"] = max(0., WALL_CLOCK_S - meta["time_s"])
        return meta

    def _require_readable(self):
        if self.final is not None:
            raise EpisodeClosed("episode finished")
        super()._require_readable()

    def reset(self, meta):
        self._require_readable()
        if self.episode >= self.reset_budget:
            raise EpisodeClosed("reset budget exhausted")
        self._options("/reset", meta)
        snapshot = self.capture.stop("error" if self.reason == "error" else "reset")
        self.capture.archive(snapshot, fps=self.ring.fps)
        try:
            return super().reset(meta)
        except Exception:
            self.complete("instance_mismatch", snapshot=snapshot)
            raise

    def finish(self):
        response = super().finish()
        self.complete("finished")
        return {**response, "resets_left": 0}

    def complete(self, reason, *, snapshot=None):
        if self.final is not None:
            return
        mismatch = snapshot is not None
        if not mismatch:
            snapshot = self.capture.stop(reason)
        self.reason = reason
        self.final = {
            "finalized": True, "graded_by": "live", "success_signal": "hidden",
            "success": snapshot["success"] and not mismatch,
            "first_success": self.capture.history[0]["success"],
            "reason": reason,
            "ended_by": {"finished": "finish", "timeout": "session_end"}.get(reason, "error"),
            "infra_error": int(mismatch), "instance_mismatch": mismatch,
            "sim_startups": 1, "resumes": 0, "replays": 0,
            "hand": self.env.rig.hand, "elapsed_s": self.status()["elapsed_s"],
            "calls": self.calls, "control_steps": self.steps, "control_steps_total": self.steps_total,
            "n_actions": self.steps, "sim_time_s": snapshot["sim_time_s"],
            "resets": self.episode, "reset_budget": self.reset_budget, "step_limit": None,
            "partial_progress": snapshot["partial_progress"] if not mismatch else None,
            "episodes": self.capture.history, "video": False,
        }
        root = self.capture.root
        write_json(root / "final.json", self.final)
        try:
            if not mismatch:
                self.capture.archive(snapshot, final=True, fps=self.ring.fps)
                self.final["video"] = snapshot["video"]
        except Exception as exc:
            self.final["capture_error"] = f"{type(exc).__name__}: {exc}"
        write_json(root / "final.json", self.final)
        (root / "capture_done").touch()


def serve(session, host, port):
    public_handler = make_handler(session)

    class Handler(public_handler):
        def log_request(self, code="-", size="-"):
            session.capture.event("http", method=self.command, path=self.path.split("?", 1)[0][:120],
                                  status=int(code), episode=session.episode, control_steps=session.steps)

    with HTTPServer((host, port), Handler) as server:
        server.timeout = .25
        print(f"AssemblyBench evaluation listening on http://{host}:{server.server_port}", flush=True)
        while not session.stop.is_set():
            server.handle_request()
    session.complete("timeout" if session.reason != "error" or session.cutoff_in_submit else "error")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--robot-assets", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "osmesa")

    from assemblybench.environment import Environment, EnvironmentConfig

    stop = Event()
    config = EnvironmentConfig(seed=args.seed, max_steps=None, terminate_on_success=False)
    with Environment(args.bundle, config=config, robot_assets=args.robot_assets) as env:
        session = TrialSession(env, args.output, stop)

        def collect(*_):
            session.cutoff_in_submit = session.reason != "error"
            stop.set()

        for trigger in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
            signal.signal(trigger, collect)
        serve(session, args.host, args.port)


if __name__ == "__main__":
    main()
