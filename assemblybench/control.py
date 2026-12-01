"""Absolute position targets and local Cartesian wrist IK."""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def position_targets(action, bounds):
    action = np.asarray(action, dtype=float)
    if action.shape != (len(bounds),):
        raise ValueError(f"Action shape must be ({len(bounds)},), got {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError("Action must be finite")
    return np.clip(action, bounds[:, 0], bounds[:, 1])


@dataclass(frozen=True)
class WristTarget:
    position: np.ndarray
    quaternion_wxyz: np.ndarray | None = None


@dataclass(frozen=True)
class IKResult:
    joints: np.ndarray
    position_error_m: float
    orientation_error_rad: float | None
    converged: bool


def quaternion_wxyz(rotation):
    return Rotation.from_matrix(rotation).as_quat(canonical=True, scalar_first=True)


def solve_wrist(
    model, data, site, actuator_slice, target, *, iterations=100,
    position_tolerance=.002, orientation_tolerance=.035,
):
    """Solve FK on scratch data. This is endpoint IK with joint limits."""
    position = np.asarray(target.position, dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Wrist position must be a finite world xyz vector")
    rotation = None
    if target.quaternion_wxyz is not None:
        quat = np.asarray(target.quaternion_wxyz, dtype=float)
        if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-10:
            raise ValueError("Wrist quaternion must be a finite nonzero wxyz vector")
        rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()

    joints = model.actuator_trnid[actuator_slice, 0]
    qpos = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    limits = model.actuator_ctrlrange[actuator_slice]
    lower = np.maximum(limits[:, 0], model.jnt_range[joints, 0])
    upper = np.minimum(limits[:, 1], model.jnt_range[joints, 1])
    data.qpos[qpos] = np.clip(data.qpos[qpos], lower, upper)
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    rotation_weight = .20

    def residual():
        mujoco.mj_kinematics(model, data)
        linear = position - data.site_xpos[site]
        if rotation is None:
            return linear, float(np.linalg.norm(linear)), None
        current = data.site_xmat[site].reshape(3, 3)
        angular = Rotation.from_matrix(rotation @ current.T).as_rotvec()
        return np.r_[linear, rotation_weight * angular], float(np.linalg.norm(linear)), float(np.linalg.norm(angular))

    error, position_error, angle_error = residual()
    for _ in range(iterations):
        if position_error <= position_tolerance and (angle_error is None or angle_error <= orientation_tolerance):
            return IKResult(data.qpos[qpos].copy(), position_error, angle_error, True)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site)
        jacobian = jac_pos[:, dofs]
        if rotation is not None:
            jacobian = np.vstack((jacobian, rotation_weight * jac_rot[:, dofs]))
        normal = jacobian @ jacobian.T + .015**2 * np.eye(len(error))
        change = jacobian.T @ np.linalg.solve(normal, error)
        change *= min(1., .18 / max(np.linalg.norm(change), 1e-12))
        start = data.qpos[qpos].copy()
        initial_error = np.linalg.norm(error)
        for scale in (1., .5, .25, .1):
            data.qpos[qpos] = np.clip(start + scale * change, lower, upper)
            error, position_error, angle_error = residual()
            if np.linalg.norm(error) < initial_error - 1e-10:
                break
        else:
            data.qpos[qpos] = start
            error, position_error, angle_error = residual()
            break

    converged = position_error <= position_tolerance and (
        angle_error is None or angle_error <= orientation_tolerance
    )
    return IKResult(data.qpos[qpos].copy(), position_error, angle_error, converged)
