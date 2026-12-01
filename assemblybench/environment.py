"""Synchronous position-controlled bimanual benchmark environment."""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .assets import LayoutError, layout, load_bundle, require_released_bundle
from .attachment import AttachmentConfig, AttachmentManager
from .control import WristTarget, position_targets, quaternion_wxyz, solve_wrist
from .evaluation import AssemblyCriteria, evaluate_assembly
from .mating import infer_mates
from .observation import Cameras
from .scene import TABLE_HALF_XY, TABLE_XY, TABLE_Z, build_scene, fragment_name

SIDES = ("left", "right")
CONTROL_SUBSTEPS = 10
DROP_CLEARANCE_M = .012
SETTLE_DWELL_S = 2.0
SETTLE_SAMPLE_S = .05
SETTLE_DRIFT_M = .0005
SETTLE_ROTATION_RAD = .01
SETTLE_PENETRATION_M = .004
SETTLE_LOAD_TOLERANCE = .20


class ResetError(RuntimeError):
    """No valid settled start was found within the configured attempts."""


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")


@dataclass(frozen=True)
class EnvironmentConfig:
    seed: int = 0
    replay: bool = False
    arrangement: str = "scattered"
    hand: str = "sharpa"
    warmup_s: float = 1.0
    settle_timeout_s: float = 5.0
    layout_attempts: int = 6
    max_steps: int | None = 1500
    width: int = 640
    height: int = 480
    images: bool = False
    privileged: bool = False
    attachment_enabled: bool = True
    fixed_anchor: bool = False
    terminate_on_success: bool = True
    sdf_initpoints: int | None = None
    sdf_iterations: int | None = None

    def __post_init__(self):
        _validate_seed(self.seed)
        if not np.isfinite(self.warmup_s) or self.warmup_s < 0:
            raise ValueError("warmup_s must be finite and nonnegative")
        if not np.isfinite(self.settle_timeout_s) or self.settle_timeout_s < self.warmup_s:
            raise ValueError("settle_timeout_s must be finite and at least warmup_s")
        if self.max_steps is not None and (type(self.max_steps) is not int or self.max_steps < 1):
            raise ValueError("max_steps must be a positive integer or None")
        if any(type(value) is not int or value < 1 for value in (self.layout_attempts, self.width, self.height)):
            raise ValueError("Attempt and image counts must be positive integers")
        if self.width > 1280 or self.height > 960:
            raise ValueError("Image dimensions exceed the 1280 × 960 offscreen buffer")


class Environment:
    """One local physics episode. For evaluation, run policies outside this process."""

    @classmethod
    def for_validation(cls, bundle, *, archived_reset=False, **kwargs):
        """Allow diagnostic assets. Opt into the old reset for recorded trajectories."""
        return cls(bundle, _validation=True, _archived_reset=archived_reset, **kwargs)

    def __init__(
        self, bundle, *, config=None, robot_assets=None, criteria=None, attachment_config=None,
        _validation=False, _archived_reset=False,
    ):
        self.config = config or EnvironmentConfig()
        self.criteria = criteria or AssemblyCriteria()
        self.attachment_config = attachment_config or AttachmentConfig()
        self.bundle = load_bundle(bundle) if isinstance(bundle, (str, Path)) else bundle
        self._natural_reset = not (_validation and _archived_reset)
        if not _validation:
            require_released_bundle(self.bundle)
            if self.config.fixed_anchor or self.config.replay:
                raise ValueError("Benchmark episodes require free fragments and a seeded tabletop layout")
        self._mates = infer_mates(self.bundle) if self.config.attachment_enabled else ()
        problems = []
        candidate = next(self._layouts(self.config.seed, problems), None)
        if candidate is None:
            raise ResetError(f"No geometric layout for seed {self.config.seed}: {'; '.join(problems)}")
        _, initial, _ = candidate
        self.model, self.rig, self.xml = build_scene(
            self.bundle, initial, robot_assets=robot_assets, hand=self.config.hand,
            sdf_initpoints=self.config.sdf_initpoints, sdf_iterations=self.config.sdf_iterations,
            mates=self._mates, attachment_config=self.attachment_config,
            fixed_anchor=self.config.fixed_anchor,
        )
        self.data = mujoco.MjData(self.model)
        self._attachment = AttachmentManager(self.model, self.data, self._mates, self.attachment_config)
        self._ik_data = mujoco.MjData(self.model)
        self.action_layout = self.rig.layout(self.model)
        self.action_names = tuple(self.action_layout["names"])
        self.action_bounds = self.model.actuator_ctrlrange.copy()
        self.control_dt = CONTROL_SUBSTEPS * self.model.opt.timestep
        self._robot_qpos = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self._robot_dofs = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        self._wrist_ids = {side: self.model.site(self.rig.wrist_sites[side]).id for side in SIDES}
        self._ids = tuple(fragment.id for fragment in self.bundle.fragments)
        self._body_ids = [self.model.body(fragment_name(fragment)).id for fragment in self._ids]
        self._anchor_index = self._ids.index(self.bundle.anchor_id)
        self._mocap_id = int(self.model.body_mocapid[self._body_ids[self._anchor_index]])
        self._settle_ids = tuple(
            fragment for fragment in self._ids if not (self.config.fixed_anchor and fragment == self.bundle.anchor_id)
        )
        self._settle_weights = np.array([
            self.model.body_mass[body] * abs(self.model.opt.gravity[2])
            for fragment, body in zip(self._ids, self._body_ids, strict=True) if fragment in self._settle_ids
        ])
        self._sdf_ids = {self.model.geom(f"fragment_sdf_{fragment}").id: fragment for fragment in self._ids}
        self._robot_geoms = self._robot_geom_ids()
        self._table_id = self.model.geom("tabletop").id
        names = ("overview", "table", *(self.rig.wrist_cameras[side] for side in SIDES))
        self.cameras = Cameras(self.model, self.data, names)
        self._done = True

    def _layouts(self, seed, problems):
        attempts = 1 if self.config.replay else self.config.layout_attempts
        for attempt in range(attempts):
            layout_seed = int(np.random.SeedSequence([seed, attempt]).generate_state(1)[0]) if attempt else seed
            try:
                initial, goals = layout(
                    self.bundle, layout_seed, replay=self.config.replay, arrangement=self.config.arrangement,
                    support_pose_limit=1 if self._natural_reset and attempt < 3 else 6,
                )
            except LayoutError as error:
                problems.append(f"layout seed {layout_seed}: {error}")
                continue
            yield layout_seed, initial, goals

    def _robot_geom_ids(self):
        root = self.model.body("base_link").id
        bodies = {root}
        for body in range(root + 1, self.model.nbody):
            if self.model.body_parentid[body] in bodies:
                bodies.add(body)
        return {geom for geom, body in enumerate(self.model.geom_bodyid) if body in bodies}

    def _initialize(self, initial):
        mujoco.mj_resetData(self.model, self.data)
        self._attachment.reset()
        home = self.rig.home_targets(self.model)
        self.data.qpos[self._robot_qpos] = home
        self.data.ctrl[:] = home
        for index, (body, pose) in enumerate(zip(self._body_ids, initial, strict=True)):
            xyz, wxyz = pose[:3, 3], quaternion_wxyz(pose[:3, :3])
            if index == self._anchor_index and self.config.fixed_anchor:
                self.data.mocap_pos[self._mocap_id] = xyz
                self.data.mocap_quat[self._mocap_id] = wxyz
            else:
                qpos = self.model.jnt_qposadr[self.model.body_jntadr[body]]
                self.data.qpos[qpos:qpos + 7] = np.r_[xyz, wxyz]
        mujoco.mj_forward(self.model, self.data)

    def _drop_poses(self, initial, layout_seed):
        poses = initial.copy()
        rng = np.random.default_rng(np.random.SeedSequence([layout_seed, 2027]))
        for fragment, pose in zip(self.bundle.fragments, poses, strict=True):
            if fragment.id not in self._settle_ids:
                continue
            tilt = Rotation.from_rotvec([*rng.uniform(-.085, .085, size=2), 0.]).as_matrix()
            pose[:3, :3] = tilt @ pose[:3, :3]
            lowest = (fragment.vertices @ pose[2, :3]).min()
            pose[2, 3] = TABLE_Z + DROP_CLEARANCE_M - lowest
        return poses

    def _table_support_forces(self):
        forces = dict.fromkeys(self._ids, 0.)
        wrench = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            left, right = map(int, contact.geom)
            other = right if left == self._table_id else left if right == self._table_id else None
            fragment = self._sdf_ids.get(other)
            if fragment is None or abs(contact.pos[2] - TABLE_Z) > .006:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            # The contact force acts on the second geom. Its reaction acts on
            # the first. Include the vertical part of tangential friction.
            vertical_force = wrench[:3] @ contact.frame.reshape(3, 3)[:, 2]
            forces[fragment] += vertical_force if left == self._table_id else -vertical_force
        return forces

    def _settle_load_ratios(self):
        forces = self._table_support_forces()
        return np.array([forces[fragment] for fragment in self._settle_ids]) / self._settle_weights

    def _settling_status(self, poses, velocities, load_ratios):
        contacts = self.contact_state()
        if load_ratios is not None:
            supported = {fragment for fragment, load in zip(self._settle_ids, load_ratios, strict=True) if load >= .10}
        else:
            supported = {row[0] for row in contacts["table"] if row[2] <= .0015}
        penetration_limit = SETTLE_PENETRATION_M if self._natural_reset else .006
        problems = []
        for i, (fragment, pose, velocity) in enumerate(zip(self.bundle.fragments, poses, velocities, strict=True)):
            points = fragment.vertices @ pose[:3, :3].T + pose[:3, 3]
            if np.any(np.abs(points[:, :2] - TABLE_XY) > np.asarray(TABLE_HALF_XY) + .001):
                problems.append(f"fragment {fragment.id} overhangs the table")
            if points[:, 2].min() < TABLE_Z - penetration_limit:
                problems.append(f"fragment {fragment.id} is more than {penetration_limit * 1000:g} mm below tabletop")
            if i == self._anchor_index and self.config.fixed_anchor:
                continue
            if fragment.id not in supported:
                problems.append(f"fragment {fragment.id} lacks load-bearing tabletop contact")
            if np.linalg.norm(velocity[:3]) > .025 or np.linalg.norm(velocity[3:]) > .25:
                problems.append(f"fragment {fragment.id} is still moving")
        if contacts["robot"] or contacts["fragment"]:
            problems.append("Initial fragments are touching a robot link or another piece")
        return problems

    def _drift_problems(self, baseline, poses):
        translation = np.linalg.norm(poses[:, :3, 3] - baseline[:, :3, 3], axis=1)
        cosine = (np.einsum("nij,nij->n", poses[:, :3, :3], baseline[:, :3, :3]) - 1.) / 2
        moving = (translation > SETTLE_DRIFT_M) | (cosine < np.cos(SETTLE_ROTATION_RAD))
        return [f"fragment {self._ids[i]} drifted during the settling dwell" for i in np.flatnonzero(moving)]

    def _settle(self):
        dt = self.model.opt.timestep
        minimum = round(self.config.warmup_s / dt)
        maximum = round(self.config.settle_timeout_s / dt)
        steps = 0 if self._natural_reset else minimum
        baseline = None
        stable_since = None
        load_sum = np.zeros(len(self._settle_ids))
        load_samples = 0
        if steps:
            mujoco.mj_step(self.model, self.data, nstep=steps)
        while True:
            mujoco.mj_forward(self.model, self.data)
            self._check_physics()
            poses, velocities = self._fragment_state()
            load_ratios = self._settle_load_ratios() if self._natural_reset else None
            problems = self._settling_status(poses, velocities, load_ratios)
            stable_duration = 0.
            if not self._natural_reset:
                if not problems or steps >= maximum:
                    return steps, stable_duration, problems, {}
            else:
                drift = self._drift_problems(baseline, poses) if baseline is not None and not problems else []
                load_problems = []
                if problems:
                    baseline = stable_since = None
                elif baseline is None or drift:
                    baseline, stable_since = poses, steps
                    load_sum[:] = load_ratios
                    load_samples = 1
                else:
                    load_sum += load_ratios
                    load_samples += 1
                    stable_duration = (steps - stable_since) * dt
                    averages = load_sum / load_samples
                    load_problems = [
                        f"fragment {fragment} average table load is {load:.2f} times its weight"
                        for fragment, load in zip(self._settle_ids, averages, strict=True)
                        if abs(load - 1.) > SETTLE_LOAD_TOLERANCE
                    ]
                    if steps >= minimum and stable_duration + 1e-12 >= SETTLE_DWELL_S and not load_problems:
                        return steps, stable_duration, [], dict(zip(self._settle_ids, averages.tolist(), strict=True))
                if steps >= maximum:
                    problems = problems or drift or load_problems or ["stable tabletop dwell was incomplete"]
                    return steps, stable_duration, problems, {}
            interval = SETTLE_SAMPLE_S if self._natural_reset else .1
            count = min(maximum - steps, round(interval / dt))
            mujoco.mj_step(self.model, self.data, nstep=count)
            steps += count

    def reset(self, seed=None, *, images=None):
        """Set initial object geometry and robot home, then preroll native physics."""
        seed = self.config.seed if seed is None else seed
        _validate_seed(seed)
        self._done = True
        problems = []
        for layout_seed, initial, self._goals in self._layouts(seed, problems):
            if self._natural_reset:
                initial = self._drop_poses(initial, layout_seed)
            self._initialize(initial)
            settle_steps, stable_duration, unsettled, load_ratios = self._settle()
            if not unsettled:
                break
            problems.append(f"layout seed {layout_seed}: {', '.join(unsettled)}")
        else:
            raise ResetError(f"Seed {seed} produced no settled layout: {'; '.join(problems)}")
        self.data.time = 0.
        mujoco.mj_forward(self.model, self.data)
        self._check_physics()
        self._seed = int(seed)
        self._layout_seed = int(layout_seed)
        self._settle_steps = settle_steps
        self._settle_stable_duration = stable_duration
        self._settle_load_ratio = load_ratios
        self._steps = 0
        self._success_since = {}
        self._success = False
        self._done = False
        self._sample_success()
        return self.observe(images=images), self.info()

    def _check_physics(self):
        warnings = {
            warning.name: int(self.data.warning[int(warning)].number)
            for warning in (
                mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL,
                mujoco.mjtWarning.mjWARN_CONTACTFULL, mujoco.mjtWarning.mjWARN_CNSTRFULL,
            )
            if self.data.warning[int(warning)].number > 0
        }
        if warnings or not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError(f"MuJoCo reported an invalid or capacity-limited state ({warnings})")

    def step(self, action, *, images=None):
        """Apply one vector of radian position targets across ten physics substeps."""
        if self._done:
            raise RuntimeError("Call reset before stepping a new episode")
        applied = position_targets(action, self.action_bounds)
        self.data.ctrl[:] = applied
        if self._mates:
            for _ in range(CONTROL_SUBSTEPS):
                mujoco.mj_step1(self.model, self.data)
                if self._attachment.update():
                    mujoco.mj_step1(self.model, self.data)
                self._sample_success()
                mujoco.mj_step2(self.model, self.data)
        else:
            mujoco.mj_step(self.model, self.data, nstep=CONTROL_SUBSTEPS)
        mujoco.mj_forward(self.model, self.data)
        self._check_physics()
        self._steps += 1
        self._sample_success()
        self._success = self._passed_dwell("joint")
        terminated = self._success and self.config.terminate_on_success
        truncated = self.config.max_steps is not None and self._steps >= self.config.max_steps and not terminated
        self._done = terminated or truncated
        return self.observe(images=images), float(self._success), terminated, truncated, self.info()

    def detach(self, left, right):
        """Trusted operator command. Remove an active weld without moving either fragment."""
        if self._done:
            raise RuntimeError("Detachment requires an active episode")
        if not self._attachment.detach(left, right):
            return False
        mujoco.mj_forward(self.model, self.data)
        self._sample_success()
        self._success = False
        return True

    def cartesian_action(self, wrists=None, fingers=None):
        """Return the synchronized position action and per-wrist endpoint IK diagnostics."""
        wrists = wrists or {}
        fingers = fingers or {}
        for mapping in (wrists, fingers):
            if invalid := set(mapping) - set(SIDES):
                raise ValueError(f"Unknown hand sides {sorted(invalid)!r}")
        action = self.data.ctrl.copy()
        self._ik_data.qpos[:] = self.data.qpos
        self._ik_data.mocap_pos[:] = self.data.mocap_pos
        self._ik_data.mocap_quat[:] = self.data.mocap_quat
        diagnostics = {}
        for side in SIDES:
            if side in wrists:
                target = wrists[side]
                if not isinstance(target, WristTarget):
                    raise TypeError(f"{side} wrist target must be a WristTarget")
                arm = self.action_layout["arm"][side]
                ik = solve_wrist(self.model, self._ik_data, self._wrist_ids[side], arm, target)
                diagnostics[side] = ik
                action[arm] = ik.joints
            if side in fingers:
                hand = self.action_layout["fingers"][side]
                targets = position_targets(fingers[side], self.action_bounds[hand])
                action[hand] = targets
        return position_targets(action, self.action_bounds), diagnostics

    def step_cartesian(self, wrists=None, fingers=None, *, require_convergence=True, images=None):
        action, diagnostics = self.cartesian_action(wrists, fingers)
        if require_convergence and any(not value.converged for value in diagnostics.values()):
            raise ValueError(f"Wrist IK failed without advancing physics: {diagnostics}")
        observation, reward, terminated, truncated, info = self.step(action, images=images)
        info["ik"] = {
            side: {
                "converged": value.converged, "position_error_m": value.position_error_m,
                "orientation_error_rad": value.orientation_error_rad,
            }
            for side, value in diagnostics.items()
        }
        return observation, reward, terminated, truncated, info

    def _fragment_state(self):
        poses = np.repeat(np.eye(4)[None], len(self._ids), axis=0)
        poses[:, :3, :3] = self.data.xmat[self._body_ids].reshape(-1, 3, 3)
        poses[:, :3, 3] = self.data.xpos[self._body_ids]
        velocity = np.empty((len(self._ids), 6))
        for i, body in enumerate(self._body_ids):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity[i], 0)
        return poses, np.roll(velocity, 3, axis=1)

    def contact_state(self):
        """Return native contact distances grouped by participant for diagnostics."""
        fragments = []
        robot = []
        table = []
        for contact in self.data.contact:
            g0, g1 = (int(geom) for geom in contact.geom)
            if g0 in self._sdf_ids and g1 in self._sdf_ids:
                fragments.append((self._sdf_ids[g0], self._sdf_ids[g1], float(contact.dist)))
            else:
                frag, other = (g0, g1) if g0 in self._sdf_ids else (g1, g0)
                if frag in self._sdf_ids:
                    row = (self._sdf_ids[frag], self.model.geom(other).name, float(contact.dist))
                    if other in self._robot_geoms:
                        robot.append(row)
                    elif other == self._table_id:
                        table.append(row)
        return {"fragment": fragments, "robot": robot, "table": table}

    def _evaluate(self):
        poses, velocities = self._fragment_state()
        contacts = self.contact_state()
        robot = [fragment for fragment, _, dist in contacts["robot"] if dist <= self.criteria.contact_gap_m]
        return evaluate_assembly(
            self._ids, self.bundle.anchor_id, poses, self._goals, velocities,
            contacts["fragment"], robot, self.criteria,
            weld_residuals=self._attachment.weld_residuals() if self.config.attachment_enabled else None,
        )

    def _sample_success(self):
        self._score = score = self._evaluate()
        physical = score["physical_success"] and (
            not self.criteria.require_release or not score["robot_contact_fragment_ids"]
        )
        for key, passes in (
            ("joint", score["at_goal"]), ("released", score["released_at_goal"]),
            ("geometric", score["geometric_success"]), ("physical", physical),
        ):
            if passes:
                self._success_since.setdefault(key, float(self.data.time))
            else:
                self._success_since.pop(key, None)

    def _duration(self, key):
        now = float(self.data.time)
        return now - self._success_since.get(key, now)

    def _passed_dwell(self, key):
        return self._duration(key) + 1e-12 >= self.criteria.dwell_s

    def info(self):
        score = self._score
        info = {
            "seed": self._seed, "step": self._steps, "success": self._success,
            "layout_seed": self._layout_seed, "settle_physics_steps": self._settle_steps,
            "settle_stable_duration_s": self._settle_stable_duration,
            "contact_counts": {name: len(rows) for name, rows in self.contact_state().items()},
        }
        if self.config.privileged:
            info["assembly"] = score
            info["settle_load_ratio"] = self._settle_load_ratio.copy()
            info["dwell_s"] = self._duration("joint")
            info["released_dwell_s"] = self._duration("released")
            info["geometric_dwell_s"] = self._duration("geometric")
            info["physical_dwell_s"] = self._duration("physical")
            info["active_welds"] = self._attachment.active_pairs
            info["terminal_checks"] = {
                "geometric_success": self._passed_dwell("geometric"),
                "physical_success": self._passed_dwell("physical"),
            }
        return info

    def attachment_events(self):
        """Return a copy of the trusted event log when privileged diagnostics are enabled."""
        if not self.config.privileged:
            raise PermissionError("Attachment diagnostics require a privileged environment")
        return tuple({**event, "ids": list(event["ids"])} for event in self._attachment.events)

    def observe(self, *, images=None):
        """Snapshot sensor arrays and synchronized camera calibration."""
        images = self.config.images if images is None else images
        observation = {
            "time_s": float(self.data.time),
            "joint_position": self.data.qpos[self._robot_qpos].copy(),
            "joint_velocity": self.data.qvel[self._robot_dofs].copy(),
            "actuator_effort": self.data.actuator_force.copy(),
            "wrist_pose": {
                side: np.r_[self.data.site_xpos[site], quaternion_wxyz(self.data.site_xmat[site].reshape(3, 3))]
                for side, site in self._wrist_ids.items()
            },
            "cameras": {name: self.render(name, rgb=images, depth=images) for name in self.cameras.names},
        }
        if self.config.privileged:
            poses, velocities = self._fragment_state()
            observation["fragments"] = {
                "ids": self._ids, "anchor_id": self.bundle.anchor_id, "pose": poses,
                "velocity": velocities, "goal_pose": self._goals.copy(),
            }
        return observation

    def render(self, camera="overview", *, width=None, height=None, rgb=True, depth=True):
        return self.cameras.render(
            camera, self.config.width if width is None else width,
            self.config.height if height is None else height, rgb=rgb, depth=depth,
        )

    def close(self):
        self.cameras.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
