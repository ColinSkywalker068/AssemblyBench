from itertools import combinations
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from assemblybench.attachment import AttachmentConfig, AttachmentManager, append_welds


class CalibrationMate:
    """Analytic planar witnesses for the constraint-level calibration fixture."""

    def __init__(self, left, right):
        self.ids = (left, right)
        self.relative = np.eye(4)
        self.relative[0, 3] = (right - left) * .04

    def measure(self, left, right, contact_points=None, **settings):
        gap = np.linalg.norm((right[:3, 3] - left[:3, 3]) - self.relative[:3, 3])
        return SimpleNamespace(
            eligible=gap <= settings["gap_m"], coverage=float(gap <= settings["gap_m"]),
            max_penetration_m=0., native_patch_contacts=0, max_gap_m=gap,
        )


def rig(count=3):
    root = ET.fromstring('<mujoco><option gravity="0 0 0" timestep=".002" integrator="implicitfast"/><worldbody/></mujoco>')
    for index in range(count):
        body = ET.SubElement(root.find("worldbody"), "body", name=f"fragment_{index}", pos=f"{index * .04} 0 0")
        ET.SubElement(body, "freejoint")
        ET.SubElement(
            body, "geom", name=f"fragment_sdf_{index}", type="box", size=".02 .02 .02",
            mass=".08", contype="0", conaffinity="0",
        )
    mates = tuple(CalibrationMate(*ids) for ids in combinations(range(count), 2))
    append_welds(root, mates)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    return model, data, AttachmentManager(model, data, mates, AttachmentConfig(dwell_s=.012, detach_cooldown_s=.024))


def tick(model, data, manager, steps):
    for _ in range(steps):
        mujoco.mj_step1(model, data)
        if manager.update():
            mujoco.mj_step1(model, data)
        mujoco.mj_step2(model, data)


def test_engage_uses_current_pose_without_state_mutation():
    model, data, manager = rig(2)
    data.qpos[7] += .0005
    data.qpos[10:14] = Rotation.from_rotvec([0, 0, .023]).as_quat(scalar_first=True)
    mujoco.mj_forward(model, data)
    start = data.qpos.copy()
    tick(model, data, manager, 6)
    assert manager.active_pairs == ()
    tick(model, data, manager, 1)
    assert manager.active_pairs == ((0, 1),)
    np.testing.assert_allclose(data.qpos, start, atol=1e-12)
    np.testing.assert_allclose(model.eq_data[0, 3:6], [.0405, 0, 0], atol=1e-12)
    np.testing.assert_allclose(model.eq_data[0, 6:10], start[10:14], atol=1e-12)
    assert np.max(np.abs(data.efc_pos)) < 1e-12


def test_wrong_pose_or_relative_speed_never_welds():
    model, data, manager = rig(2)
    data.qpos[7] += .02
    tick(model, data, manager, 20)
    assert not manager.active_pairs
    data.qpos[7] = .04
    data.qpos[10:14] = [0, 1, 0, 0]
    tick(model, data, manager, 15)
    assert not manager.active_pairs
    data.qpos[10:14] = [1, 0, 0, 0]
    data.qvel[6] = .04
    tick(model, data, manager, 15)
    assert not manager.active_pairs


def test_cycle_free_detach_disarms_the_whole_cut_until_separation():
    model, data, manager = rig()
    tick(model, data, manager, 15)
    assert len(manager.active_pairs) == 2
    left, right = manager.active_pairs[0]
    assert manager.detach(left, right)
    tick(model, data, manager, 30)
    assert len(manager.active_pairs) == 1
    assert not manager.detach(left, right)
    # Fixture initialization for a separated state. The production detach method
    # has made no changes to qpos or qvel.
    data.qpos[7 * right] += .016
    tick(model, data, manager, 10)
    data.qpos[7 * right] = .04 * right
    tick(model, data, manager, 20)
    assert len(manager.active_pairs) == 2
    manager.reset()
    assert not manager.active_pairs
    assert not manager.events
