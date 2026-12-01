"""Private terminal grading and evidence captured inside the simulator sidecar."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np

from assemblybench._efe.standard.rcb_limited import StandardRing
from assemblybench.attachment import _errors, _relative
from assemblybench.robot import SIDES


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def frozen_digest(env):
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, kind))
    mujoco.mj_getState(env.model, env.data, state, kind)
    return sha256(state.tobytes()).hexdigest()


def terminal_progress(env):
    score = env._evaluate()
    poses, _ = env._fragment_state()
    by_id = dict(zip(env._ids, poses, strict=True))
    welds = env._attachment.weld_residuals()
    limits = env.criteria
    gate = env.attachment_config
    adjacency = {fragment: set() for fragment in by_id}
    interfaces = []
    for pair in env._mates:
        left, right = pair.ids
        a, b = by_id[left], by_id[right]
        translation, rotation = _errors(_relative(a, b), pair.relative)
        patch = pair.measure(a, b, gap_m=gate.surface_gap_m, max_penetration_m=gate.max_penetration_m,
                             min_coverage=gate.min_coverage)
        correct = translation <= limits.position_m and rotation <= limits.orientation_rad and patch.eligible
        residual = welds.get(pair.ids)
        stable_bond = bool(residual is not None and residual[0] <= limits.weld_position_m
                           and residual[1] <= limits.weld_orientation_rad)
        if correct and stable_bond:
            adjacency[left].add(right)
            adjacency[right].add(left)
        interfaces.append({"fragments": [left, right], "translation_error_m": translation,
                           "rotation_error_rad": rotation, "mating_surface_coverage": patch.coverage,
                           "max_patch_penetration_m": patch.max_penetration_m,
                           "correct": bool(correct), "stable_bond": stable_bond})

    remaining = set(adjacency)
    components = []
    while remaining:
        pending = [min(remaining)]
        component = {pending[0]}
        while pending:
            new = adjacency[pending.pop()] - component
            pending.extend(new)
            component.update(new)
        remaining.difference_update(component)
        components.append(sorted(component))
    largest = max(components, key=len)
    return {"matched_fragment_fraction": score["matched_fraction"],
            "anchor_connected_fraction": score["connected_fraction"],
            "geometric_success": env._passed_dwell("geometric"),
            "physical_success": env._passed_dwell("physical"),
            "relative_errors_by_fragment": score["fragments"],
            "correct_interface_count": sum(interface["correct"] for interface in interfaces),
            "interface_count": len(interfaces), "interfaces": interfaces,
            "largest_correctly_connected_subassembly": {"size": len(largest), "fragments": largest}}


class TrialRecord:
    def __init__(self, output, env, *, video):
        self.root = output
        self.env = env
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.episodes = self.root / "episodes"
        self.episodes.mkdir()
        self.video = video
        self.history = []
        self.stream = None
        self.frozen = None
        self.rows = []
        self.current = None
        self.video_error = None
        self.last_video_step = None
        self.event("service_started", robot=env.rig.id, hand=env.rig.hand, seed=env.config.seed,
                   bundle_sha256=env.bundle.bundle_hash)

    def event(self, event, **data):
        with (self.root / "episode.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"event": event, "utc_epoch_s": time.time(), **data}, allow_nan=False) + "\n")

    def start(self, observation):
        digest = frozen_digest(self.env)
        if self.frozen is not None and digest != self.frozen:
            raise RuntimeError("reset did not reproduce the frozen simulator start")
        self.frozen = digest
        self.current = self.episodes / f"{len(self.history):03d}"
        self.current.mkdir()
        self.rows = []
        self.last_video_step = self.video_error = None
        self.record_step(observation)
        self.event("episode_started", episode=len(self.history), frozen_sha256=digest)

    def record_step(self, observation):
        self.rows.append((observation["time_s"], observation["joint_position"], observation["joint_velocity"],
                          observation["actuator_effort"], self.env.data.ctrl.copy(),
                          np.stack([observation["wrist_pose"][side] for side in SIDES])))

    def frame(self, rgb, step, fps):
        if not self.video or self.video_error is not None or step == self.last_video_step:
            return
        try:
            if self.stream is None:
                from imageio.v2 import get_writer

                self.stream = get_writer(self.current / "replay.mp4", format="FFMPEG", mode="I", fps=fps,
                                         codec="libx264", macro_block_size=1, pixelformat="yuv420p",
                                         output_params=["-movflags", "+faststart", "-threads", "2"])
            self.stream.append_data(rgb)
            self.last_video_step = step
        except Exception as exc:
            self.video_error = f"{type(exc).__name__}: {exc}"

    def stop(self, reason):
        success = reason not in ("error", "instance_mismatch") and self.env._passed_dwell("joint")
        progress = None if reason in ("error", "instance_mismatch") else terminal_progress(self.env)
        steps = len(self.rows) - 1
        snapshot = {"episode": len(self.history), "reason": reason, "success": bool(success),
                    "control_steps": steps, "sim_time_s": float(self.rows[-1][0]),
                    "attachment_events": list(self.env._attachment.events), "partial_progress": progress}
        self.history.append(snapshot)
        return snapshot

    def archive(self, snapshot, *, final=False, fps=10):
        if self.video and self.last_video_step != snapshot["control_steps"] and self.video_error is None:
            try:
                self.frame(self.env.render("overview", depth=False)["rgb"], snapshot["control_steps"], fps)
            except Exception as exc:
                self.video_error = f"{type(exc).__name__}: {exc}"
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception as exc:
                self.video_error = f"{type(exc).__name__}: {exc}"
            finally:
                self.stream = None
        names = ("time_s", "joint_position", "joint_velocity", "actuator_effort", "target", "wrist_pose_wxyz")
        columns = zip(*self.rows, strict=True)
        path = self.current / "trajectory.npz"
        np.savez_compressed(path, **dict(zip(names, map(np.asarray, columns), strict=True)),
                            joint_names=np.asarray(self.env.action_names), wrist_order=np.asarray(SIDES))
        video_path = self.current / "replay.mp4"
        snapshot["video"] = video_path.is_file() and video_path.stat().st_size > 0 and self.video_error is None
        snapshot["video_error"] = self.video_error
        write_json(self.current / "summary.json", snapshot)
        self.event("episode_ended", episode=snapshot["episode"], reason=snapshot["reason"],
                   control_steps=snapshot["control_steps"])
        if final:
            shutil.copyfile(path, self.root / "trajectory.npz")
            if snapshot["video"]:
                shutil.copyfile(video_path, self.root / "replay.mp4")
        self.rows = []


class TrialRing(StandardRing):
    """Add private 10 Hz execution video to the same RGB captures as EFE's history."""
    def __init__(self, record):
        super().__init__()
        self.record = record

    def feed(self, rec, last=False):
        super().feed(rec, last)
        if not self.active or not self.record.video:
            return
        step = int(rec._clock())
        if step % self.every or self.record.last_video_step == step:
            return
        latest = self.frames[-1] if self.frames else None
        if latest is not None and latest[0] == step and "overview" in latest[1]:
            rgb = latest[1]["overview"]
        else:
            rgb, _ = rec._grab(["overview"], False)
            rgb = rgb["overview"]
        self.record.frame(rgb, step, self.fps)
