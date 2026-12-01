"""Stateless robot kinematics for the EFE standard endpoint."""

from math import dist
from threading import Lock

import mujoco
import numpy as np

from .._efe.hands import FINGERS
from .._efe.standard.rcb_limited import fk_response, ik_response, parse_kinematics, quat_angle
from ..control import WristTarget, quaternion_wxyz, solve_wrist


class RobotKinematics:
    """Expose the robot's mechanical frames using private MuJoCo scratch data."""

    def __init__(self, env):
        model = self._model = env.model
        self._data = mujoco.MjData(model)
        self._lock = Lock()
        self._home = env.rig.home_targets(model)
        joints = model.actuator_trnid[:, 0]
        self._qpos = model.jnt_qposadr[joints]
        joint_names = [model.joint(int(joint)).name for joint in joints]

        base = model.body("base_link").id
        robot_bodies = {base}
        for body in range(base + 1, model.nbody):
            if model.body_parentid[body] in robot_bodies:
                robot_bodies.add(body)
        self._bodies = {
            body.name: body.id
            for body in (model.body(index) for index in sorted(robot_bodies))
            if body.name
        }

        self._arms = {}
        self._sites = {}
        self.tcp_spec = {}
        for side, frame in env.rig.wrist_sites.items():
            site = model.site(frame)
            self._sites[frame] = site.id
            self._arms[frame] = env.action_layout["arm"][side]
            transform = np.eye(4)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, site.quat)
            transform[:3, :3] = rotation.reshape(3, 3)
            transform[:3, 3] = site.pos
            self.tcp_spec[frame] = {
                "parent_link": model.body(int(model.site_bodyid[site.id])).name,
                "link_T_frame": transform.tolist(),
                "definition": "The hand mount frame used by wrist IK and Cartesian control.",
            }
            for finger in FINGERS:
                public_name = site_name = f"{side}_{finger}_fingertip"
                if env.rig.hand == "wuji":
                    short_side = side[0]
                    vendor_finger = finger if finger in ("thumb", "pinky") else f"{finger}_finger"
                    site_name = f"{short_side}_wuji_{short_side}_{vendor_finger}_tip"
                site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
                if site_id >= 0 and model.site_bodyid[site_id] in robot_bodies:
                    self._sites[public_name] = site_id

        wrists = list(self._arms)
        self.spec = {
            "endpoint": "/kinematics",
            "joint_names": joint_names,
            "frame": "world",
            "base_pose_proprio": None,
            "quaternion_order": "wxyz",
            "links": [*self._bodies, *self._sites],
            "tcp_frames": wrists.copy(),
            "ee_frames": wrists.copy(),
            "ik_targets": wrists.copy(),
            "ik": {"solver": "damped least squares", "tol_pos_m": .002, "tol_rot_rad": .035, "max_iters": 100},
        }

    def query(self, body):
        """Parse an EFE request and produce a JSON-ready FK or IK response."""
        try:
            request = parse_kinematics(body, self.spec)
        except (TypeError, OverflowError) as error:
            raise ValueError(f"malformed kinematics request: {error}") from None
        if request["op"] == "fk":
            return fk_response(self.forward(request["q"], request["links"]), self.spec["frame"])
        return self.solve(
            request["targets"], request["seed"], tol_pos_m=request["tol_pos_m"],
            tol_rot_rad=request["tol_rot_rad"], max_iters=request["max_iters"],
        )

    def forward(self, q, links):
        """Return world xyz and wxyz for each requested robot frame at q."""
        with self._lock:
            self._data.qpos[self._qpos] = q
            mujoco.mj_kinematics(self._model, self._data)
            return {name: self._pose(name) for name in links}

    def _pose(self, name):
        if name in self._sites:
            site = self._sites[name]
            position = self._data.site_xpos[site]
            rotation = self._data.site_xmat[site].reshape(3, 3)
            return [*position.tolist(), *quaternion_wxyz(rotation).tolist()]
        if name not in self._bodies:
            raise ValueError(f"Unknown robot frame {name!r}")
        body = self._bodies[name]
        return [*self._data.xpos[body].tolist(), *self._data.xquat[body].tolist()]

    def solve(self, targets, seed, *, tol_pos_m, tol_rot_rad, max_iters):
        """Solve the requested wrists within joint limits from a robot joint seed."""
        errors = {}
        converged = True
        q = np.array(self._home if seed is None else seed, dtype=float)
        with self._lock:
            self._data.qpos[self._qpos] = q
            for frame, pose in targets.items():
                if frame not in self._arms:
                    raise ValueError(f"Unknown IK wrist frame {frame!r}")
                arm = self._arms[frame]
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        result = solve_wrist(
                            self._model, self._data, self._sites[frame], arm,
                            WristTarget(pose[:3], pose[3:]), iterations=max_iters,
                            position_tolerance=tol_pos_m, orientation_tolerance=tol_rot_rad,
                        )
                except (FloatingPointError, np.linalg.LinAlgError):
                    self._data.qpos[self._qpos] = q
                    mujoco.mj_kinematics(self._model, self._data)
                    actual = self._pose(frame)
                    errors[frame] = (dist(pose[:3], actual[:3]), quat_angle(pose[3:], actual[3:]))
                    converged = False
                    continue
                q[arm] = result.joints
                errors[frame] = (result.position_error_m, result.orientation_error_rad)
                converged &= result.converged
        return ik_response(q, converged, errors, self.spec["frame"])
