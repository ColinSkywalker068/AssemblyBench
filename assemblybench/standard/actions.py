"""Map EFE action rows to synchronized AssemblyBench actuator targets."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from assemblybench.robot import SIDES

MAX_ROW_DT = .5
MAX_CHUNK_S = 10.


class ActionLayout:
    def __init__(self, env, kinematics):
        self.kinematics = kinematics
        self.bounds = env.action_bounds
        joint_names = tuple(kinematics.spec["joint_names"])
        self.wrists = env.rig.wrist_sites
        self.fingers = env.action_layout["fingers"]
        self.pose_slices, self.finger_slices = {}, {}
        cartesian = []
        finger_names = []
        for side in SIDES:
            frame = self.wrists[side]
            self.pose_slices[side] = slice(len(cartesian), len(cartesian) + 7)
            cartesian.extend(f"{frame}_{name}" for name in ("x", "y", "z", "qw", "qx", "qy", "qz"))
            names = joint_names[self.fingers[side]]
            self.finger_slices[side] = slice(len(cartesian), len(cartesian) + len(names))
            cartesian.extend(names)
            finger_names.extend(names)
        limits = dict(zip(joint_names, self.bounds.tolist(), strict=True))
        self.spec = {
            "joint_position": {
                "dim": len(joint_names), "layout": list(joint_names), "units": "rad", "limits": limits,
                "semantics": "Left arm, right arm, left fingers, right fingers. Absolute joint position targets. "
                             "Hold applies each row immediately. Linear starts from the current target.",
            },
            "ee_pose": {
                "dim": len(cartesian), "layout": cartesian,
                "units": "Per side: wrist position in metres, quaternion wxyz, finger targets in radians.",
                "frame": "world", "quaternion_order": "wxyz", "ee_frames": list(self.wrists.values()),
                "hand_limits": {name: limits[name] for name in finger_names},
                "semantics": "Left wrist and fingers, then right wrist and fingers. The TCP is the rigid flange "
                             "before the palm. Joint-limited IK feeds position servos. Linear interpolates wrist "
                             "position and fingers linearly and orientation by shortest-path SLERP. Hold applies the "
                             "row for its whole interval. IK has no collision checking. An infeasible row and its "
                             "later rows are not executed. Rows are 0.02 to 0.5 seconds apart for both types.",
            },
            "not_yet": ["joint_delta", "joint_velocity", "ee_delta", "joint_torque"],
        }

    @staticmethod
    def _clip(values, bounds, offset, clipped):
        bounded = np.clip(values, *bounds.T)
        for row, column in np.argwhere(values != bounded):
            clipped.append({"row": int(row), "index": int(column) + offset, "reason": "joint_limit"})
        return bounded

    def validate(self, action_type, values):
        spec = self.spec.get(action_type)
        if not isinstance(spec, dict):
            raise ValueError("type must be joint_position or ee_pose")
        dim = spec["dim"]
        if values.ndim != 2 or values.shape[1] != dim or not len(values):
            raise ValueError(f"actions must have shape (nonempty rows, {dim}) for {action_type}")
        clipped = []
        if action_type == "joint_position":
            return self._clip(values, self.bounds, 0, clipped), clipped

        rows = values.copy()
        for side in SIDES:
            pose = self.pose_slices[side]
            quats = rows[:, pose.start + 3:pose.stop]
            # Scale first to avoid overflow on large but finite JSON values.
            scale = np.max(np.abs(quats), axis=1)
            if np.any(scale < 1e-8):
                raise ValueError("ee_pose requires nonzero wrist quaternions (wxyz)")
            quats /= scale[:, None]
            quats /= np.linalg.norm(quats, axis=1)[:, None]
            fingers = self.finger_slices[side]
            rows[:, fingers] = self._clip(rows[:, fingers], self.bounds[self.fingers[side]], fingers.start, clipped)
        return rows, sorted(clipped, key=lambda report: (report["row"], report["index"]))

    def commands(self, action_type, rows, initial, count, linear):
        """Plan a chunk before motion. Failed IK leaves its entire row unexecuted."""
        commands, plan = [], []
        previous = initial
        weights = np.linspace(0., 1., count + 1)[1:, None]
        for index, row in enumerate(rows):
            if action_type == "joint_position":
                targets = previous + (row - previous) * weights if linear else np.repeat(row[None], count, axis=0)
            else:
                targets, result = self._cartesian_row(row, previous, count, weights if linear else None)
                plan.append({"row": index, "ok": result["ok"], "error": result["error"]})
                if not result["ok"]:
                    break
            commands.extend(targets)
            previous = targets[-1]
        return commands, plan

    def _cartesian_row(self, row, initial, count, weights):
        ends = {self.wrists[side]: row[self.pose_slices[side]] for side in SIDES}
        finger_ends = {side: row[self.finger_slices[side]] for side in SIDES}
        if weights is None:
            targets = {name: pose[None] for name, pose in ends.items()}
            fingers = {side: value[None] for side, value in finger_ends.items()}
        else:
            start = self.kinematics.forward(initial, list(ends))
            targets, fingers = {}, {}
            for side in SIDES:
                name = self.wrists[side]
                a, b = np.asarray(start[name]), ends[name]
                position = a[:3] + (b[:3] - a[:3]) * weights
                rotations = Rotation.from_quat([a[3:], b[3:]], scalar_first=True)
                quats = Slerp([0., 1.], rotations)(weights[:, 0]).as_quat(scalar_first=True)
                targets[name] = np.hstack((position, quats))
                q = initial[self.fingers[side]]
                fingers[side] = q + (finger_ends[side] - q) * weights

        commands, seed = [], initial
        for index in range(1 if weights is None else count):
            result = self.kinematics.solve({name: values[index] for name, values in targets.items()}, seed,
                                           tol_pos_m=.00025, tol_rot_rad=.008, max_iters=100)
            if not result["ok"]:
                return [], result
            seed = np.asarray(result["q"], dtype=float)
            for side in SIDES:
                seed[self.fingers[side]] = fingers[side][index]
            commands.append(seed)
        return (commands * count if weights is None else commands), result


def chunk_timing(meta, rows, control_dt):
    dt = meta.get("dt", control_dt)
    if not control_dt <= dt <= MAX_ROW_DT:
        raise ValueError(f"dt must be in [{control_dt:g}, {MAX_ROW_DT:g}] seconds")
    count = round(dt / control_dt)
    if abs(dt - count * control_dt) > 1e-8:
        raise ValueError(f"dt must be a whole multiple of {control_dt:g} seconds")
    if len(rows) * count * control_dt > MAX_CHUNK_S + 1e-9:
        raise ValueError(f"rows times dt must be at most max_chunk_s = {MAX_CHUNK_S:g} seconds")
    return count, len(rows) * dt
