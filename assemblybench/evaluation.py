"""Assembly scoring from physical state and native contacts."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class AssemblyCriteria:
    position_m: float = .004
    orientation_rad: float = .08
    linear_speed_m_s: float = .025
    angular_speed_rad_s: float = .25
    contact_gap_m: float = .0015
    max_penetration_m: float = .004
    weld_position_m: float = .002
    weld_orientation_rad: float = .05
    dwell_s: float = .5
    require_release: bool = False

    def __post_init__(self):
        tolerances = (value for key, value in vars(self).items() if key != "require_release")
        if not all(np.isfinite(value) and value > 0 for value in tolerances):
            raise ValueError("Assembly tolerances must be finite and positive")


def evaluate_assembly(ids, anchor_id, poses, goals, velocities, contacts, held, criteria, *, weld_residuals=None):
    """Score orientation and translation in the anchor frame.

    Velocities use [linear xyz, angular xyz]. Contacts may include the
    optional signed distance that was measured by the simulator. An explicit
    weld map selects physical assembly scoring, including when it is empty.
    """
    anchor = ids.index(anchor_id)
    measured = np.linalg.inv(poses[anchor]) @ poses
    expected = np.linalg.inv(goals[anchor]) @ goals
    translation = np.linalg.norm(measured[:, :3, 3] - expected[:, :3, 3], axis=1)
    delta = measured[:, :3, :3] @ expected[:, :3, :3].transpose(0, 2, 1)
    angle = Rotation.from_matrix(delta).magnitude()
    linear = np.linalg.norm(velocities[:, :3], axis=1)
    angular = np.linalg.norm(velocities[:, 3:], axis=1)
    matched = (translation <= criteria.position_m) & (angle <= criteria.orientation_rad)
    still = (linear <= criteria.linear_speed_m_s) & (angular <= criteria.angular_speed_rad_s)

    edges = {fragment: set() for fragment in ids}
    maximum_penetration = 0.0
    for left, right, *distance in contacts:
        gap = distance[0] if distance else 0.
        maximum_penetration = max(maximum_penetration, -gap)
        if weld_residuals is None and gap <= criteria.contact_gap_m:
            edges[left].add(right)
            edges[right].add(left)
    welds_stable = True
    if weld_residuals is not None:
        for (left, right), (position, orientation) in weld_residuals.items():
            if position <= criteria.weld_position_m and orientation <= criteria.weld_orientation_rad:
                edges[left].add(right)
                edges[right].add(left)
            else:
                welds_stable = False
    connected = {anchor_id}
    remaining = [anchor_id]
    while remaining:
        neighbors = edges[remaining.pop()] - connected
        connected.update(neighbors)
        remaining.extend(neighbors)

    rows = {}
    for index, fragment in enumerate(ids):
        rows[fragment] = {
            "position_error_m": float(translation[index]),
            "orientation_error_rad": float(angle[index]),
            "linear_speed_m_s": float(linear[index]),
            "angular_speed_rad_s": float(angular[index]),
            "pose_match": bool(matched[index]),
            "connected_to_anchor": fragment in connected,
        }
    loose = np.arange(len(ids)) != anchor
    nonpenetrating = maximum_penetration <= criteria.max_penetration_m
    geometric_success = bool(np.all(matched) and nonpenetrating)
    physical_success = bool(welds_stable and len(connected) == len(ids) and np.all(still) and nonpenetrating)
    supported = geometric_success and physical_success
    released = supported and not held
    return {
        "fragments": rows,
        "matched_fraction": float(np.mean(matched[loose])),
        "connected_fraction": (len(connected) - 1) / (len(ids) - 1),
        "maximum_fragment_penetration_m": maximum_penetration,
        "robot_contact_fragment_ids": sorted(set(held)),
        "geometric_success": geometric_success,
        "physical_success": physical_success,
        "active_weld_count": None if weld_residuals is None else len(weld_residuals),
        "at_goal": released if criteria.require_release else supported,
        "supported_at_goal": supported,
        "released_at_goal": released,
    }
