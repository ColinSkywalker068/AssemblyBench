"""Force-driven calibration of the assembly mechanism on four real SDF solids.

This is an isolated fixture test. The guide uses body forces to exercise
native contact, dynamic welds and reassembly without a robot or pose writes.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import trimesh

from ..assets import convert
from ..attachment import AttachmentConfig, AttachmentManager, append_welds
from ..evaluation import AssemblyCriteria, evaluate_assembly
from ..mating import infer_mates
from ..scene import fragment_body, look_at, numbers

DT = .002
SIDE = .04
PIECES = (0, 1, 2, 3)
COLORS = ((.15, .56, .82, 1), (.91, .64, .22, 1), (.26, .68, .47, 1), (.66, .40, .72, 1))


def fixture_bundle(directory):
    source = directory / "raw_calibration"
    source.mkdir()
    for i in PIECES:
        mesh = trimesh.creation.box(extents=[SIDE] * 3)
        mesh.apply_translation([(i - 1.5) * SIDE, 0, SIDE / 2])
        mesh.export(source / f"piece_{i}.obj")
    return convert(source, directory / "calibration_bundle", meters_per_unit=1., anchor_id=0)


def fixture_model(bundle, mates, config, wrong):
    root = ET.fromstring(
        '<mujoco model="Reversible weld calibration">'
        '<option timestep=".002" integrator="implicitfast" sdf_initpoints="80" sdf_iterations="20" '
        'iterations="80" cone="elliptic" impratio="10"/>'
        '<visual><global offwidth="640" offheight="360"/></visual><worldbody/><asset/></mujoco>'
    )
    world = root.find("worldbody")
    asset = root.find("asset")
    ET.SubElement(world, "geom", name="guide_table", type="box", pos="0 0 -.025", size=".40 .25 .025",
                  rgba=".47 .50 .54 1", friction=".10 .002 .0001", priority="1", solref=".008 1")
    ET.SubElement(world, "light", pos=".1 -.5 .7", dir="-.1 .5 -.7", diffuse=".55 .55 .55")
    camera = (.34, -.44, .46)
    ET.SubElement(world, "camera", name="overview", pos=numbers(camera),
                  xyaxes=look_at(camera, (.015, .035, .035)), fovy="38")
    x = (-.13, -.061, .047, .116)
    for i, fragment in enumerate(bundle.fragments):
        pose = np.eye(4)
        pose[:3, 3] = x[i], 0., SIDE / 2 + .0004
        if i == 1 and wrong:
            pose[:3, :3] = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
        fragment_body(world, asset, fragment, pose, False, COLORS[i])
    append_welds(root, mates, config=config)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Guide:
    def __init__(self, bundle, mates, config, *, wrong=False, video=None):
        self.bundle = bundle
        self.model = fixture_model(bundle, mates, config, wrong)
        self.data = mujoco.MjData(self.model)
        self.manager = AttachmentManager(self.model, self.data, mates, config)
        self.bodies = [self.model.body(f"fragment_{i}").id for i in PIECES]
        self.fragment_geoms = {self.model.geom(f"fragment_sdf_{i}").id: i for i in PIECES}
        self.video = video
        self.renderer = mujoco.Renderer(self.model, width=640, height=360) if video else None
        self.scene_option = mujoco.MjvOption()
        self.scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        self.snapshots = []
        self.contact_count = 0
        self.deepest = 0.
        self.phase = ""
        mujoco.mj_forward(self.model, self.data)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def positions(self):
        return self.data.xpos[self.bodies].copy()

    def _force(self, i, point, yaw):
        body = self.bodies[i]
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
        position = self.data.xpos[body]
        force = 100 * (np.asarray(point) - position[:2]) - 5 * velocity[3:5]
        self.data.xfrc_applied[body, :2] = np.clip(force, -3., 3.)
        if yaw is not None:
            goal = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
            present = self.data.xmat[body].reshape(3, 3)
            rotation = Rotation.from_matrix(goal @ present.T).as_rotvec()
            torque = .10 * rotation - .002 * velocity[:3]
            self.data.xfrc_applied[body, 3:] = np.clip(torque, -.02, .02)

    def _capture(self):
        if self.renderer is None:
            return
        self.renderer.update_scene(self.data, camera="overview", scene_option=self.scene_option)
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 640, 45), fill=(20, 30, 44))
        draw.text((15, 8), f"{self.phase}    {self.data.time:.2f} s", fill="white")
        draw.text((15, 24), f"Active welds: {self.manager.active_pairs}     Force-guided SDF fixture", fill="white")
        stream = BytesIO()
        image.save(stream, format="PNG")
        self.video.stdin.write(stream.getvalue())

    def run(self, label, seconds, targets=None):
        self.phase = label
        targets = targets or {}
        self.deepest = 0.
        self.contact_count = 0
        for step in range(round(seconds / DT)):
            mujoco.mj_step1(self.model, self.data)
            if self.manager.update():
                mujoco.mj_step1(self.model, self.data)
            self.data.xfrc_applied[:] = 0.
            for i, (point, yaw) in targets.items():
                self._force(i, point, yaw)
            for contact in self.data.contact:
                if all(int(geom) in self.fragment_geoms for geom in contact.geom):
                    self.deepest = max(self.deepest, -float(contact.dist))
                    self.contact_count += 1
            if step % 20 == 0:
                self._capture()
            mujoco.mj_step2(self.model, self.data)
        self.data.xfrc_applied[:] = 0.
        mujoco.mj_forward(self.model, self.data)
        warnings = [int(warning.number) for warning in self.data.warning]
        if any(warnings):
            raise RuntimeError(f"MuJoCo warnings during {label}: {warnings}")
        score = self.score()
        record = {
            "phase": label, "time_s": float(self.data.time), "positions_m": self.positions().tolist(),
            "active_pairs": self.manager.active_pairs, "fragment_contact_samples": self.contact_count,
            "maximum_native_fragment_penetration_m": self.deepest,
            "weld_residuals": {str(key): value for key, value in self.manager.weld_residuals().items()},
            "geometric_success": score["geometric_success"], "physical_success": score["physical_success"],
        }
        self.snapshots.append(record)
        return record

    def score(self):
        poses = np.repeat(np.eye(4)[None], len(PIECES), axis=0)
        poses[:, :3, 3] = self.positions()
        poses[:, :3, :3] = self.data.xmat[self.bodies].reshape(-1, 3, 3)
        velocity = np.empty((len(PIECES), 6))
        for i, body in enumerate(self.bodies):
            twist = np.empty(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, body, twist, 0)
            velocity[i] = np.r_[twist[3:], twist[:3]]
        goals = np.stack([fragment.T_A_F for fragment in self.bundle.fragments])
        contacts = [
            (*[self.fragment_geoms[int(geom)] for geom in contact.geom], float(contact.dist))
            for contact in self.data.contact if all(int(geom) in self.fragment_geoms for geom in contact.geom)
        ]
        return evaluate_assembly(PIECES, 0, poses, goals, velocity, contacts, [], AssemblyCriteria(),
                                 weld_residuals=self.manager.weld_residuals())


def _stabilize_pair(guide, left, right, label, *, yaw=0., seating=.0005):
    start = guide.positions()
    point = start[left, :2]
    return guide.run(label, 1.1, {left: (point, 0.), right: (point + [SIDE - seating, 0.], yaw)})


def perform_trial(bundle, order, *, wrong=False, video=None):
    mates = infer_mates(bundle)
    settings = AttachmentConfig()
    guide = Guide(bundle, mates, settings, wrong=wrong, video=video)
    try:
        guide.run("Starting separated", .25)
        if wrong:
            record = _stabilize_pair(guide, 0, 1, "Rejected rotated insertion", yaw=np.pi / 2, seating=.002)
            score = guide.score()["fragments"][1]
            record["wrong_pair_error"] = score
            if (guide.manager.active_pairs or not record["fragment_contact_samples"]
                    or score["orientation_error_rad"] < 1.4 or score["position_error_m"] > settings.position_m):
                raise RuntimeError(f"Expected physical collision without attachment: {record}")
        else:
            for left, right in order:
                first = _stabilize_pair(guide, left, right, f"Joining {left} and {right}")
                if (left, right) not in guide.manager.active_pairs:
                    raise RuntimeError(f"Expected subassembly weld: {first}")
            before = guide.positions()
            guide.run("Merging the two subassemblies", 1.3, {
                0: (before[0, :2], 0.),
                2: (before[1, :2] + [SIDE - .0006, 0.], 0.),
            })
            if len(guide.manager.active_pairs) != 3:
                raise RuntimeError(f"Expected a three-edge weld forest: {guide.snapshots[-1]}")
            resting = guide.run("Combined assembly at rest", .55)
            if not resting["geometric_success"] or not resting["physical_success"]:
                raise RuntimeError(f"Combined assembly did not meet both criteria: {resting}")

            before = guide.positions()
            transport = guide.run("Transport using a force on fragment 0", 1.4, {
                0: (before[0, :2] + [.10, .06], 0.),
            })
            after = guide.positions()
            displacement = np.linalg.norm(after - before, axis=1)
            transport["displacement_m"] = displacement.tolist()
            if np.min(displacement) < .06 or len(guide.manager.active_pairs) != 3:
                raise RuntimeError(f"Bonded transport failed: {displacement}")
            guide.run("Settling before deliberate detach", .45)

            if not guide.manager.detach(1, 2):
                raise RuntimeError("Expected existing weld across the chosen cut")
            before = guide.positions()
            guide.run("Detached, held near mating pose", .30)
            if (1, 2) in guide.manager.active_pairs:
                raise RuntimeError("Detached edge reattached before separation")
            guide.run("Separating both subassemblies", .75, {
                0: (before[0, :2], 0.), 2: (before[2, :2] + [.025, 0.], 0.),
            })
            seated = guide.positions()
            guide.run("Reassembling after rearm", 1.25, {
                0: (seated[0, :2], 0.), 2: (seated[1, :2] + [SIDE - .0006, 0.], 0.),
            })
            final = guide.run("Released after reassembly", .55)
            if len(guide.manager.active_pairs) != 3 or not (final["geometric_success"] and final["physical_success"]):
                raise RuntimeError(f"Reassembly failed: {guide.snapshots[-1]}")
        return {
            "mujoco_version": mujoco.__version__, "attachment_config": vars(settings),
            "order": order, "wrong_orientation": wrong, "events": guide.manager.events,
            "phases": guide.snapshots,
        }
    finally:
        guide.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = fixture_bundle(args.output)
    cases = (
        ("order_a", ((0, 1), (2, 3)), False), ("order_b", ((2, 3), (0, 1)), False),
        ("rejected_rotation", ((0, 1),), True),
    )
    for name, order, wrong in cases:
        video = None
        if args.video:
            video = subprocess.Popen([
                "ffmpeg", "-loglevel", "error", "-y", "-threads", "1", "-f", "image2pipe",
                "-framerate", "25", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(args.output / f"{name}.mp4"),
            ], stdin=subprocess.PIPE)
        try:
            report = perform_trial(bundle, order, wrong=wrong, video=video)
            (args.output / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(name, [event["event"] for event in report["events"]], flush=True)
        finally:
            if video:
                video.stdin.close()
                if video.wait():
                    raise RuntimeError("ffmpeg failed to encode the calibration trial")


if __name__ == "__main__":
    main()
