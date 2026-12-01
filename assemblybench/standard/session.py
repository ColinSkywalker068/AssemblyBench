"""One paused AssemblyBench episode behind EFE's public sensor and control interface."""
import time

import mujoco
import numpy as np

from assemblybench._efe import hands
from assemblybench._efe.standard import rcb1, rcb_limited as rcb
from assemblybench.robot import SIDES
from .actions import ActionLayout, MAX_CHUNK_S, chunk_timing
from .kinematics import RobotKinematics

# EFE advertises reset availability as a positive integer. Development resets
# are unlimited, so the capability counter is a fixed sentinel until finish.
RESET_AVAILABLE = 2**31 - 1
MAX_FRAMES = 240
GL_TO_CV = np.diag([1., -1., -1., 1.])
TASK_TEXT = "Reassemble the fragments on the table with the two dexterous hands. Use only the robot interface."


class EpisodeClosed(ValueError):
    """A command is unavailable in the current episode state."""


def camera_to_world(extrinsic):
    """Convert one or more 3x4 world-to-OpenCV matrices into 4x4 poses."""
    rotation = np.swapaxes(extrinsic[..., :3], -1, -2)
    position = -(rotation @ extrinsic[..., 3:4])
    result = np.zeros((*rotation.shape[:-2], 4, 4))
    result[..., :3, :3] = rotation
    result[..., :3, 3:4] = position
    result[..., 3, 3] = 1.
    return result


class StandardSession:
    def __init__(self, env):
        if env.config.privileged or env.config.terminate_on_success or env.config.max_steps is not None:
            raise ValueError("Standard mode requires a public environment without a terminal evaluation policy")
        self.env = env
        self.hz = round(1. / env.control_dt)
        self.kinematics = RobotKinematics(env)
        self.actions = ActionLayout(env, self.kinematics)
        self.ring = rcb.StandardRing()
        self.calls = self.rows = self.steps = self.steps_total = self.episode = 0
        self.chunk_id = self.obs_id = 0
        self.reason = None
        self.first_request = None
        self.env.reset(images=False)
        self.spec = self._spec()
        self.ring.configure(self.spec)
        self.spec["timing"]["recorder"] = self.ring.spec()
        rcb.check_spec(self.spec)

    def _spec(self):
        env = self.env
        model = env.model
        names = self.kinematics.spec["joint_names"]
        n = len(names)
        frames = self.kinematics.spec["tcp_frames"]
        bases = self.kinematics.forward(env.rig.home_targets(model), ["base_link"])
        groups = {name: f"{side}_{group}"
                  for group in ("arm", "fingers") for side in SIDES
                  for name in names[env.action_layout[group][side]]}
        joints = []
        for name, joint, force in zip(names, model.actuator_trnid[:, 0], model.actuator_forcerange, strict=True):
            limits = [max(abs(force))]
            if model.jnt_actfrclimited[joint]:
                limits.append(max(abs(model.jnt_actfrcrange[joint])))
            joints.append({"name": name, "group": groups[name], "type": "revolute", "unit": "rad",
                           "position_limits": model.jnt_range[joint].tolist(),
                           "velocity_limit": None, "effort_limit": float(min(limits))})
        cameras = {}
        for name, camera in env.cameras.ids.items():
            frame = env.render(name, rgb=False, depth=False)
            transform = frame["T_world_camera"]
            body = int(model.cam_bodyid[camera])
            mount = {"type": "static", "extrinsic_cv": frame["T_camera_world"][:3].tolist(),
                     "cam2world_gl": (transform @ GL_TO_CV).tolist()}
            if body:
                parent = model.body(body).name
                if parent not in self.kinematics.spec["links"]:
                    raise RuntimeError("A robot camera must mount to a published robot link")
                pose = np.eye(4)
                pose[:3, :3] = env.data.xmat[body].reshape(3, 3)
                pose[:3, 3] = env.data.xpos[body]
                mount = {"type": "link", "parent_link": parent,
                         "link_T_cam_cv": np.linalg.solve(pose, transform).tolist()}
            cameras[name] = {"rgb": True, "depth": True, "mounted": "robot" if body else "static",
                             "resolution": [frame["width"], frame["height"]],
                             "intrinsic_cv": frame["K"].tolist(), "mount": mount}

        proprio = names + [f"{name}_vel" for name in names] + [f"{name}_effort" for name in names]
        proprio += [f"{frame}_{axis}" for frame in frames for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")]
        proprio += [f"{name}_target" for name in names]
        return {
            "protocol": rcb.PROTOCOL, "simulator": f"MuJoCo {mujoco.__version__}", "robot": env.rig.id,
            "hand": env.rig.hand, "hand_info": hands.info(env.rig.hand), "task_text": TASK_TEXT,
            "control_hz": self.hz, "control_dt": env.control_dt,
            "physics_substeps": round(env.control_dt / model.opt.timestep),
            "physics_hz": round(1. / model.opt.timestep),
            "max_chunk_s": MAX_CHUNK_S, "max_video_fps": self.hz, "max_frames_per_call": MAX_FRAMES,
            "cameras": cameras, "default_cameras": ["overview", "table"],
            "action_types": self.actions.spec, "proprio_layout": proprio,
            "proprio_groups": {
                "joint_pos": [0, n, "measured joint positions (rad)"],
                "joint_vel": [n, n, "measured joint velocities (rad/s)"],
                "joint_effort": [2 * n, n, "measured actuator efforts (N m)"],
                "gripper_opening": [3 * n, 0, "the dexterous hands have no scalar opening"],
                "tcp_pose": [3 * n, 7 * len(frames), "world wrist flange xyz (m) and wxyz, per TCP frame"],
                "joint_target": [3 * n + 7 * len(frames), n, "current commanded position targets (rad)"],
            },
            "static": {},
            "world": {"frame": "world", "up": "+z", "units": {"length": "m", "angle": "rad", "time": "s"},
                      "quaternion_order": "wxyz", "camera_axes": "OpenCV x right, y down, z forward"},
            "budget": {"reset": RESET_AVAILABLE, "steps": None, "wall_clock_s": None,
                       "clock": "time_s is wall time since the first request. No time limit is applied."},
            "reset": "Repeatable development reset using the service's starting seed. The reset counter is a capability marker.",
            "success_signal": "hidden",
            "timing": {"realtime": False, "submit": "Advances physics synchronously. A hold maintains the current targets.",
                       "observe": "Reads the paused state or its recent recorded history."},
            "on_service_error": "Read /status before issuing another command. A simulation error ends the current episode.",
            "robot_spec": {
                "name": env.rig.id, "joints": joints, "grippers": {},
                "base": {"type": "fixed", "pose": bases["base_link"]},
                "controller": {"type": "position", "control_hz": self.hz,
                               "gains": {name: {"stiffness": float(model.actuator_gainprm[i, 0]),
                                                "damping": float(-model.actuator_biasprm[i, 2])}
                                         for i, name in enumerate(names)}},
                "tcp": self.kinematics.tcp_spec,
            },
            "kinematics": self.kinematics.spec,
            "depth": {"modes": list(rcb.DEPTH_MODES), "default": "none", "invalid": 0, "kind": "z-depth",
                      "unit": "m", "max_m": rcb.DEPTH_MAX_M, "frames_encoding": "uint16 mm, zlib",
                      "noise": rcb.DEPTH_NOISE},
        }

    def touch(self):
        if self.first_request is None:
            self.first_request = time.monotonic()

    def status(self):
        self.touch()
        return {"calls": self.calls, "step": self.rows, "control_steps": self.steps,
                "done": self.reason is not None, "reason": self.reason, "elapsed_s": time.monotonic() - self.first_request,
                "episode": self.episode, "control_steps_total": self.steps_total,
                "resets_left": 0 if self.reason == "finished" else RESET_AVAILABLE, "resumes": 0}

    def finish(self):
        self._require_active()
        self.calls += 1
        self.reason = "finished"
        return {"ok": True, **self.status()}

    def _require_active(self):
        if self.reason is not None:
            raise EpisodeClosed("episode finished")

    def _require_readable(self):
        if self.reason == "finished":
            raise EpisodeClosed("episode finished")

    def _proprio(self):
        obs = self.env.observe(images=False)
        return np.concatenate((obs["joint_position"], obs["joint_velocity"], obs["actuator_effort"],
                               *(obs["wrist_pose"][side] for side in SIDES), self.env.data.ctrl)).astype(np.float32)

    def _grab(self, cameras, want_depth):
        rgb, depth = {}, {}
        for camera in cameras:
            frame = self.env.render(camera, depth=want_depth)
            rgb[camera] = frame["rgb"]
            if want_depth:
                depth[camera] = frame["depth_m"]
        return rgb, depth

    def _extrinsics(self, cameras):
        return {camera: self.env.render(camera, rgb=False, depth=False)["T_camera_world"][:3] for camera in cameras}

    def _meta(self, cameras, **extra):
        status = self.status()
        elapsed = status.pop("elapsed_s")
        status.pop("resumes")
        calibration = {}
        for camera, extrinsic in self._extrinsics(cameras).items():
            spec = self.spec["cameras"][camera]
            calibration[camera] = {"intrinsic_cv": spec["intrinsic_cv"], "extrinsic_cv": extrinsic.tolist(),
                                   "cam2world_gl": (camera_to_world(extrinsic) @ GL_TO_CV).tolist(),
                                   "image_size": spec["resolution"]}
        return {**status, "ok": True, "stopped": None, "sim_time_s": self.steps / self.hz, "time_s": elapsed,
                "time_left_s": None, "proprio": {"layout": self.spec["proprio_layout"], "now": self._proprio().tolist()},
                "cameras": calibration, **extra}

    def _options(self, path, meta, steps=0):
        rcb.parse_request("/observe", meta, {})
        rcb.check_common(path, meta, self.spec)
        cameras = meta.get("cameras")
        if cameras is None:
            cameras = list(self.spec["default_cameras"])
        if any(camera not in self.spec["cameras"] for camera in cameras):
            raise ValueError("cameras must be a list of published camera names")
        if meta.get("note") is not None and not isinstance(meta["note"], str):
            raise ValueError("note must be text")
        if meta.get("include_depth") is not None and type(meta["include_depth"]) is not bool:
            raise ValueError("include_depth must be a boolean")
        video = meta.get("video")
        if video is None:
            video = "mp4" if path == "/submit" else "frames"
        if video not in rcb.VIDEO_MODES:
            raise ValueError(f"video must be one of {rcb.VIDEO_MODES}")
        meta["video"] = video
        fps = meta.get("video_fps", self.ring.fps)
        every = round(self.hz / fps)
        depth = rcb.depth_mode(meta)
        frame_count = 1 + (steps + every - 1) // every
        rcb.check_frames(len(cameras), frame_count,
                         depth in ("frames", "legacy"), self.spec["max_frames_per_call"])
        return cameras, every, depth, video, self.hz / every

    def _recorder(self, options):
        cameras, every, depth, _, _ = options
        return rcb.Recorder(cameras, every, self._grab, self._proprio, self._extrinsics, lambda: self.steps,
                            depth=depth, clock_hz=self.hz, ring=self.ring)

    def _result(self, meta, parts):
        for part, kind, data, attrs in tuple(parts):
            prefix, _, camera = part.partition("/")
            if prefix == "extrinsic_cv" and self.spec["cameras"][camera]["mounted"] == "robot":
                extrinsics = np.frombuffer(data, dtype=attrs["dtype"]).reshape(attrs["shape"])
                parts.append(rcb1.array_part(f"cam2world_gl/{camera}", camera_to_world(extrinsics) @ GL_TO_CV))
        return rcb.with_frame_step(meta, parts)

    def _present(self, options, **extra):
        cameras, _, _, video, fps = options
        rec = self._recorder(options)
        rec.tick(force=True, last=True)
        return self._meta(cameras, **extra), rec.parts("frames" if video in ("mp4", "both") else video, fps)

    def observe(self, meta):
        self._require_readable()
        options = self._options("/observe", meta)
        if meta.get("seconds", 0.) > 0:
            raise ValueError(rcb.OBSERVE_SECONDS_GONE)
        if meta.get("seconds", 0.) < 0 or meta.get("last_s", 0.) < 0:
            raise ValueError("seconds and last_s must be nonnegative")
        last_s = meta.get("last_s", 0.)
        if last_s > 0 and options[2] in ("frames", "legacy"):
            raise ValueError('history records RGB only. Request depth "last", or use last_s = 0 for depth frames')
        if last_s > 0:
            frames = self.ring.select(last_s, meta.get("video_fps", self.ring.fps))
            rcb.check_frames(len(options[0]), max(1, len(frames)), limit=self.spec["max_frames_per_call"])
        self.calls += 1
        self.obs_id += 1
        extra = {"obs_id": self.obs_id, "seconds": 0, "control_steps_watch": 0, "last_s": 0.}
        if last_s > 0 and self.ring.frames:
            # EFE's history helper expects a callback that reads a single current frame.
            def present(request):
                return self._present(self._options("/observe", request), **extra)

            return self._result(*rcb.observe_history(self.spec, present, meta, last_s, self.ring))
        return self._result(*self._present(options, **extra))

    def submit(self, meta, parts):
        self._require_active()
        rcb.parse_request("/observe", meta, parts)
        rcb.check_common("/submit", meta, self.spec)
        if "actions" in meta:
            inline = meta["actions"]
            if not isinstance(inline, list) or any(
                not isinstance(row, list) or any(type(value) not in (int, float) for value in row) for row in inline
            ):
                raise ValueError("inline actions must be rows of JSON numbers")
        hold = rcb.hold_request(meta, parts, self.spec)
        start = self.env.data.ctrl.copy()
        interpolation = meta.get("interpolate") or "linear"
        plan, clipped = [], []
        if hold:
            action_type, seconds, planned = hold
            count = round(seconds * self.hz)
            options = self._options("/submit", meta, count)
            steps = [start] * count
        else:
            action_type = meta.get("type")
            values = rcb.parse_request("/submit", meta, parts)
            rows, clipped = self.actions.validate(action_type, values)
            count, planned = chunk_timing(meta, rows, self.env.control_dt)
            declared = len(rows) * count
            options = self._options("/submit", meta, declared)
            steps, plan = self.actions.commands(action_type, rows, start, count, interpolation == "linear")

        self.calls += 1
        self.chunk_id += 1
        self.ring.active = bool(steps)
        recorder = self._recorder(options)
        try:
            if steps:
                recorder.tick(force=True)
                for index, target in enumerate(steps, 1):
                    self.env.step(target, images=False)
                    self.steps += 1
                    self.steps_total += 1
                    if not hold and index % count == 0:
                        self.rows += 1
                    final = index == len(steps)
                    recorder.tick(force=final, last=final)
            else:
                recorder.tick(force=True, last=True)
        finally:
            self.ring.active = False

        executed = 0 if hold else len(steps) // count
        extra = {"chunk_id": self.chunk_id, "type": action_type, "executed_rows": executed,
                 "control_steps_chunk": len(steps), "duration_s": len(steps) / self.hz, "planned_duration_s": planned,
                 "n_clipped": len(clipped), "clipped": clipped, "plan": plan}
        if hold:
            extra["hold"] = True
        cameras, _, _, video, fps = options
        return self._result(self._meta(cameras, **extra), recorder.parts(video, fps))

    def reset(self, meta):
        self._require_readable()
        options = self._options("/reset", meta)
        self.env.reset(images=False)
        self.calls += 1
        self.episode += 1
        self.steps = self.rows = 0
        self.reason = None
        self.ring.clear()
        return self._result(*self._present(options))

    def query(self, body):
        self._require_readable()
        return self.kinematics.query(body)
