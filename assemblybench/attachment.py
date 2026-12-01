"""Private geometric gates and cycle-free runtime welds for fragment assembly."""
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .control import quaternion_wxyz


@dataclass(frozen=True)
class AttachmentConfig:
    position_m: float = .0025
    orientation_rad: float = .06
    surface_gap_m: float = .0012
    max_penetration_m: float = .0015
    min_coverage: float = .50
    relative_linear_m_s: float = .025
    relative_angular_rad_s: float = .20
    dwell_s: float = .080
    detach_cooldown_s: float = .25
    rearm_position_m: float = .007
    rearm_orientation_rad: float = .14
    weld_timeconst_s: float = .012
    weld_torquescale_m: float = .08

    def __post_init__(self):
        if not all(np.isfinite(value) and value > 0 for value in vars(self).values()):
            raise ValueError("Attachment thresholds must be finite and positive")
        if self.min_coverage > 1:
            raise ValueError("Mating coverage is a fraction between zero and one")
        if self.rearm_position_m <= self.position_m or self.rearm_orientation_rad <= self.orientation_rad:
            raise ValueError("Detachment rearm requires separation outside the weld capture range")


def _weld_name(ids):
    return f"_assembly_weld_{ids[0]}_{ids[1]}"


def append_welds(root, mates, body_names=None, *, config=None):
    """Declare inactive body welds. GT poses are absent from equality targets."""
    config = config or AttachmentConfig()
    if not mates:
        return
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    for pair in mates:
        left, right = pair.ids
        names = body_names if body_names is not None else {left: f"fragment_{left}", right: f"fragment_{right}"}
        ET.SubElement(
            equality, "weld", name=_weld_name(pair.ids), body1=names[left], body2=names[right],
            active="false", relpose="0 0 0 1 0 0 0", anchor="0 0 0",
            solref=f"{config.weld_timeconst_s} 1", solimp=".95 .995 .0004 .5 2",
            torquescale=str(config.weld_torquescale_m),
        )


def _relative(left, right):
    relative = np.eye(4)
    relative[:3, :3] = left[:3, :3].T @ right[:3, :3]
    relative[:3, 3] = left[:3, :3].T @ (right[:3, 3] - left[:3, 3])
    return relative


def _errors(measured, desired):
    translation = float(np.linalg.norm(measured[:3, 3] - desired[:3, 3]))
    delta = measured[:3, :3] @ desired[:3, :3].T
    # atan2 retains precision at both zero and pi radians.
    sine = np.linalg.norm([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]]) / 2
    cosine = (np.trace(delta) - 1) / 2
    return translation, float(np.arctan2(sine, cosine))


def _component(root, edges):
    connected = {root}
    pending = [root]
    while pending:
        node = pending.pop()
        for left, right in edges:
            other = right if node == left else left if node == right else None
            if other is not None and other not in connected:
                connected.add(other)
                pending.append(other)
    return connected


@dataclass
class _Disarmed:
    since: float
    separated: bool = False


class AttachmentManager:
    """Private per-model state. Call after kinematics/collision at each physics tick."""

    def __init__(self, model, data, mates, config=None, *, body_names=None):
        self.model = model
        self.data = data
        self.config = config or AttachmentConfig()
        self._mates = {pair.ids: pair for pair in mates}
        if len(self._mates) != len(mates) or any(left >= right for left, right in self._mates):
            raise ValueError("Mating pairs must use unique ascending fragment IDs")
        self._eq = {ids: model.equality(_weld_name(ids)).id for ids in self._mates}
        fragments = sorted({value for ids in self._mates for value in ids})
        self._body = {
            value: model.body(body_names[value] if body_names is not None else f"fragment_{value}").id
            for value in fragments
        }
        self._geoms = {
            geom: fragment for fragment in fragments
            if (geom := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fragment_sdf_{fragment}")) >= 0
        }
        self._initial_eq_data = {eq: model.eq_data[eq].copy() for eq in self._eq.values()}
        self.reset()

    @property
    def active_pairs(self):
        return tuple(sorted(ids for ids, eq in self._eq.items() if self.data.eq_active[eq]))

    @property
    def events(self):
        return tuple(self._events)

    def reset(self):
        for eq, original in self._initial_eq_data.items():
            self.data.eq_active[eq] = False
            self.model.eq_data[eq] = original
        self._eligible_since = {}
        self._disarmed = {}
        self._events = []
        self._last_time = None

    def _pose(self, fragment):
        body = self._body[fragment]
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[body]
        return pose

    def _velocity(self, fragment):
        velocity = np.empty(6, dtype=float)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self._body[fragment], velocity, 0
        )
        return velocity

    def _contacts(self):
        pairs = {}
        for contact in self.data.contact:
            a = self._geoms.get(int(contact.geom[0]))
            b = self._geoms.get(int(contact.geom[1]))
            if a is not None and b is not None:
                key = tuple(sorted((a, b)))
                pairs.setdefault(key, []).append((contact.pos.copy(), float(contact.dist)))
        return pairs

    def _engage(self, ids, relative, time, position_error, angle_error, measurement, penetration):
        eq = self._eq[ids]
        self.model.eq_data[eq, :3] = 0.
        self.model.eq_data[eq, 3:6] = relative[:3, 3]
        self.model.eq_data[eq, 6:10] = quaternion_wxyz(relative[:3, :3])
        self.data.eq_active[eq] = True
        self._events.append({
            "event": "attached", "ids": list(ids), "time_s": time,
            "position_error_m": position_error, "orientation_error_rad": angle_error,
            "mating_coverage": float(measurement.coverage),
            "maximum_penetration_m": penetration,
            "native_patch_contacts": int(measurement.native_patch_contacts),
        })

    def update(self):
        """Return whether any constraint was activated at the current physics time."""
        now = float(self.data.time)
        if self._last_time is not None and now < self._last_time - 1e-12:
            raise RuntimeError("Reset attachment state before rewinding simulation time")
        self._last_time = now
        if not self._mates:
            return False
        active = set(self.active_pairs)
        poses = {fragment: self._pose(fragment) for fragment in self._body}
        contacts = None
        velocity = {}
        changed = False
        cfg = self.config
        for ids, pair in sorted(self._mates.items()):
            a, b = ids
            first = _component(a, active)
            if b in first:
                self._eligible_since.pop(ids, None)
                continue
            left, right = poses[a], poses[b]
            measured = _relative(left, right)
            translation, angle = _errors(measured, pair.relative)
            if disarmed := self._disarmed.get(ids):
                if translation >= cfg.rearm_position_m or angle >= cfg.rearm_orientation_rad:
                    disarmed.separated = True
                if not disarmed.separated or now - disarmed.since + 1e-12 < cfg.detach_cooldown_s:
                    continue
                del self._disarmed[ids]

            eligible = translation <= cfg.position_m and angle <= cfg.orientation_rad
            if not eligible:
                self._eligible_since.pop(ids, None)
                continue
            for fragment in ids:
                if fragment not in velocity:
                    velocity[fragment] = self._velocity(fragment)
            w_a, v_a = velocity[a][:3], velocity[a][3:]
            w_b, v_b = velocity[b][:3], velocity[b][3:]
            offset = right[:3, 3] - left[:3, 3]
            relative_linear = v_b - v_a - np.cross(w_a, offset)
            if (np.linalg.norm(relative_linear) > cfg.relative_linear_m_s
                    or np.linalg.norm(w_b - w_a) > cfg.relative_angular_rad_s):
                self._eligible_since.pop(ids, None)
                continue

            if contacts is None:
                contacts = self._contacts()
            rows = contacts.get(ids, ())
            native_penetration = max((-distance for _, distance in rows), default=0.)
            second = _component(b, active)
            for (p, q), other_rows in contacts.items():
                if (p, q) != ids and ((p in first and q in second) or (p in second and q in first)):
                    native_penetration = max(native_penetration, max(-distance for _, distance in other_rows))
            if native_penetration > cfg.max_penetration_m:
                self._eligible_since.pop(ids, None)
                continue
            measure = pair.measure(
                left, right, np.asarray([point for point, _ in rows]).reshape(-1, 3),
                gap_m=cfg.surface_gap_m, max_penetration_m=cfg.max_penetration_m,
                min_coverage=cfg.min_coverage,
            )
            penetration = max(0., native_penetration, float(measure.max_penetration_m))
            if not measure.eligible or penetration > cfg.max_penetration_m:
                self._eligible_since.pop(ids, None)
                continue
            since = self._eligible_since.setdefault(ids, now)
            if now - since + 1e-12 >= cfg.dwell_s:
                self._engage(ids, measured, now, translation, angle, measure, penetration)
                active.add(ids)
                self._eligible_since.pop(ids, None)
                changed = True
        return changed

    def detach(self, left, right):
        """Open an active edge and disarm alternative mates spanning its cut."""
        ids = tuple(sorted((left, right)))
        active = set(self.active_pairs)
        if ids not in active:
            return False
        eq = self._eq[ids]
        self.data.eq_active[eq] = False
        active.remove(ids)
        first = _component(ids[0], active)
        second = _component(ids[1], active)
        time = float(self.data.time)
        for pair in self._mates:
            a, b = pair
            if (a in first and b in second) or (a in second and b in first):
                self._disarmed[pair] = _Disarmed(time)
                self._eligible_since.pop(pair, None)
        self._events.append({"event": "detached", "ids": list(ids), "time_s": time})
        return True

    def weld_residuals(self):
        """Return physical translation and rotation errors against achieved weld references."""
        result = {}
        for ids in self.active_pairs:
            eq_data = self.model.eq_data[self._eq[ids]]
            expected = np.eye(4)
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, eq_data[6:10])
            expected[:3, :3] = matrix.reshape(3, 3)
            expected[:3, 3] = eq_data[3:6]
            measured = _relative(self._pose(ids[0]), self._pose(ids[1]))
            result[ids] = _errors(measured, expected)
        return result
