"""Pinned DexHandExam Marvin embodiment and scene-specific wrist sensors."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np

from ._efe import arm_rig, hands
from .robot_assets import robot_asset_root, verify_robot_assets

SIDES = arm_rig.SIDES
BASE_POS = (0.14, 0.0, 0.10)
HOME_ARMS = {
    "left": (-1.39289176, -0.22845331, 0.80846958, -2.45203965, -0.31716223, 1.01786080, -1.27456986),
    "right": (0.76195964, -0.16217787, -0.15541032, -2.45203965, 0.04947318, 1.04096638, 1.51523760),
}


@dataclass(frozen=True)
class RobotSpec:
    """Action partition and flange-attached frame names for the selected hand."""

    hand: str

    @property
    def wrist_sites(self):
        return {side: f"{side}_wrist" for side in SIDES}

    @property
    def wrist_cameras(self):
        return {side: f"{side}_wrist_camera" for side in SIDES}

    @property
    def id(self):
        return f"marvin-bimanual-{hands.info(self.hand)['robot']}"

    def layout(self, model):
        result = arm_rig.layout(model)
        count = hands.info(self.hand)["finger_actuators"]
        if result["dim"] != 14 + 2 * count or any(
            index.stop - index.start != count for index in result["fingers"].values()
        ):
            raise ValueError("Compiled Marvin actuator layout differs from the pinned embodiment")
        return result

    def home_targets(self, model):
        self.layout(model)
        return arm_rig.default_targets(model, arm_pose=HOME_ARMS)

    def hand_body_ids(self, model, side):
        return arm_rig.hand_body_ids(model, side)


def _wrist_camera_axes():
    # The Wave reference frame points +Z along the fingers and +X into the grip.
    # View the working volume from behind the palm, with dorsal -X image-up.
    forward = np.array([0.37, 0.0, 1.0])
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [-1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return " ".join(f"{v:.12g}" for v in (*right, *up))


def _configure_wave_servos(root):
    # Match grinder_crank's dissipative velocity bias and its fingertip pads.
    # Mirror these changes through the normal EFE mount sequence.
    world = root.find("worldbody")
    joints = {joint.get("name"): joint for joint in world.iter("joint")}
    joint_defaults = {
        default.get("class"): default.find("joint")
        for default in root.iter("default") if default.find("joint") is not None
    }
    for actuator in root.find("actuator").findall("general"):
        bias = actuator.get("biasprm").split()
        bias[2] = "-0.9"
        actuator.set("biasprm", " ".join(bias))
        joint = joints[actuator.get("joint")]
        force = joint_defaults[joint.get("class")].get("actuatorfrcrange")
        actuator.set("forcerange", force)
        actuator.set("forcelimited", "true")
    for geom in world.iter("geom"):
        if "fingertip_collision" in geom.get("name", ""):
            geom.set("friction", "1.5 0.005 0.0001")


def build_robot(asset_dir=None, hand="sharpa"):
    """Return the EFE robot's MJCF root and its AssemblyBench interface."""
    asset_dir = robot_asset_root(asset_dir)
    hand = hands.canonical(hand)
    spec = RobotSpec(hand)
    verify_robot_assets(asset_dir, hand)
    sharpa_dir = asset_dir / "hand"
    root = arm_rig.sharpa_root(sharpa_dir)
    root.set("model", spec.id)
    if hand == "sharpa":
        _configure_wave_servos(root)
    arm_rig.mount_marvin(
        root, base_pos=BASE_POS, hand=hand, active=SIDES, sharpa_folder=sharpa_dir,
        tianji_folder=asset_dir / "tianji", wuji_folder=asset_dir / "wuji_v2_2",
    )
    for side in SIDES:
        mount = root.find(f".//body[@name='{arm_rig.DEFAULT_MOUNTS[side]}']")
        ET.SubElement(mount, "site", name=spec.wrist_sites[side], size="0.004", group="5")
        ET.SubElement(mount, "camera", name=spec.wrist_cameras[side], pos="-0.075 0 -0.055",
                      xyaxes=_wrist_camera_axes(), fovy="74")
    return root, spec
