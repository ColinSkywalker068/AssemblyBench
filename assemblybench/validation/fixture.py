"""Replay original-mesh mating paths under a force-only calibration fixture."""

from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..assets import layout, load_bundle
from ..attachment import AttachmentConfig, AttachmentManager, append_welds
from ..evaluation import AssemblyCriteria, evaluate_assembly
from ..mating import infer_mates
from ..scene import PALETTE, fragment_body, fragment_name, look_at, numbers, workcell
from ..sdf import configure_sdf, verify_compiled
from .physics import ContactRenderer


def audited_paths(audit):
    """Extract complete witnessed direction lists. They remain trial inputs."""
    found = {}
    for row in audit["orders"]:
        order = tuple(row["order"])
        if order != tuple(row["accepted_prefix"]):
            continue
        prefix = []
        moves = []
        for fragment in order:
            prefix.append(fragment)
            key = ",".join(str(value) for value in prefix)
            witness = next((
                entry for entry in audit["transitions"].get(key, ())
                if entry.get("verdict") == "accepted" and entry.get("choice") == fragment
                and entry.get("outward_direction") is not None
            ), None)
            if witness is None:
                break
            direction = np.asarray(witness["outward_direction"], dtype=float)
            distance = float(witness["insertion_distance_m"])
            if direction.shape != (3,) or not np.isfinite(direction).all() or not np.isfinite(distance):
                raise ValueError(f"Invalid witness at {key}")
            if distance <= 0 or np.linalg.norm(direction) < 1e-8:
                raise ValueError(f"Degenerate witness at {key}")
            moves.append((fragment, tuple((direction / np.linalg.norm(direction)).tolist()), distance))
        if len(moves) == len(order):
            found[order] = tuple(moves)
    return found


class _Video:
    width, height = 640, 480
    fps = 25

    def __init__(self, model, path):
        self.renderer = ContactRenderer(model, "fixture", width=self.width, height=self.height)
        self.proc = subprocess.Popen([
            "ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-video_size", f"{self.width}x{self.height}", "-framerate", str(self.fps),
            "-i", "-", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(path),
        ], stdin=subprocess.PIPE)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.renderer.close()
            self.proc.stdin.close()
            code = self.proc.wait()
            if code:
                raise RuntimeError(f"ffmpeg failed with exit code {code}")
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait()

    def capture(self, data, line):
        image = Image.fromarray(self.renderer.draw(data))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, self.width, 26), fill=(12, 17, 23))
        draw.text((9, 8), line, fill=(248, 248, 245))
        self.proc.stdin.write(image.tobytes())


class _Fixture:
    def __init__(self, bundle, goals, parking, mates, config):
        self.bundle = bundle
        self.anchor = bundle.anchor_id
        self.goal = {f.id: pose for f, pose in zip(bundle.fragments, goals, strict=True)}
        self.commands = {fragment: point.copy() for fragment, point in parking.items()}
        root = ET.fromstring(
            '<mujoco><option timestep=".002" integrator="implicitfast" cone="elliptic" '
            'iterations="80" impratio="10"/><asset/><worldbody/></mujoco>'
        )
        configure_sdf(root.find("option"))
        world, asset = workcell(root)
        position = (1.52, -1.33, 1.94)
        ET.SubElement(world, "camera", name="fixture", pos=numbers(position),
                      xyaxes=look_at(position, (.55, -.05, 1.01)), fovy="48")
        for index, fragment in enumerate(bundle.fragments):
            pose = self.goal[fragment.id].copy()
            if fragment.id != self.anchor:
                pose[:3, 3] = self.commands[fragment.id]
            fragment_body(world, asset, fragment, pose, fragment.id == self.anchor, PALETTE[index % len(PALETTE)])
        append_welds(root, mates, config=config)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        verify_compiled(self.model, [fragment.id for fragment in bundle.fragments])
        self.data = mujoco.MjData(self.model)
        self.manager = AttachmentManager(self.model, self.data, mates, config=config)
        self.bodies = {f.id: self.model.body(fragment_name(f.id)).id for f in bundle.fragments}
        self.sdf_geoms = {self.model.geom(f"fragment_sdf_{f.id}").id: f.id for f in bundle.fragments}
        self.fragment_penetration_max = 0.
        self.table_penetration_max = 0.
        self.max_force = 0.
        self.steps = 0
        self.frame_step = round(1 / (_Video.fps * self.model.opt.timestep))
        self.phases = []
        mujoco.mj_forward(self.model, self.data)

    @property
    def attached(self):
        reached = {self.anchor}
        while True:
            before = len(reached)
            for left, right in self.manager.active_pairs:
                if {left, right} & reached:
                    reached.update((left, right))
            if len(reached) == before:
                return reached

    def _forces(self, attached, desired_velocities, hold):
        self.data.xfrc_applied[:] = 0
        if not hold:
            return
        velocity = np.empty(6)
        for fragment, target in self.commands.items():
            if fragment in attached:
                continue
            body = self.bodies[fragment]
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            position = self.data.xpos[body]
            desired_velocity = desired_velocities.get(fragment, np.zeros(3))
            acceleration = 3300 * (target - position) + 110 * (desired_velocity - velocity[3:])
            limit = np.linalg.norm(acceleration)
            if limit > 40:
                acceleration *= 40 / limit
            current = self.data.xmat[body].reshape(3, 3)
            desired = self.goal[fragment][:3, :3]
            error = Rotation.from_matrix(desired @ current.T).as_rotvec()
            axes = self.data.ximat[body].reshape(3, 3)
            inertia = (axes * self.model.body_inertia[body]) @ axes.T
            force = self.model.body_mass[body] * (acceleration - self.model.opt.gravity)
            self.data.xfrc_applied[body, :3] = force
            self.data.xfrc_applied[body, 3:] = inertia @ (2500 * error - 100 * velocity[:3])
            self.max_force = max(self.max_force, float(np.linalg.norm(force)))

    def step(self, desired_velocities=None, *, hold=True, video=None, label="", score_criteria=None):
        mujoco.mj_step1(self.model, self.data)
        changed = self.manager.update()
        if changed:
            mujoco.mj_step1(self.model, self.data)
        self._forces(self.attached, desired_velocities or {}, hold)
        score = self.terminal_score(score_criteria, refresh=False) if score_criteria else None
        table = self.model.geom("tabletop").id
        for contact in self.data.contact:
            g1, g2 = map(int, contact.geom)
            sdf_count = int(g1 in self.sdf_geoms) + int(g2 in self.sdf_geoms)
            if sdf_count == 2:
                self.fragment_penetration_max = max(self.fragment_penetration_max, -float(contact.dist))
            elif sdf_count == 1 and table in (g1, g2):
                self.table_penetration_max = max(self.table_penetration_max, -float(contact.dist))
        mujoco.mj_step2(self.model, self.data)
        self.steps += 1
        if video and self.steps % self.frame_step == 0:
            video.capture(self.data, f"{self.data.time:5.2f} s   {label}   active welds {len(self.manager.active_pairs)}")
        return score

    def move(self, fragment, target, speed, phase, video):
        start = self.commands[fragment].copy()
        delta = target - start
        nsteps = max(1, int(np.ceil(1.5 * np.linalg.norm(delta) / speed / self.model.opt.timestep)))
        before = float(self.data.time)
        for i in range(1, nsteps + 1):
            if fragment in self.attached:
                break
            s = i / nsteps
            self.commands[fragment] = start + delta * s*s*(3 - 2*s)
            velocities = {fragment: delta * (6*s*(1-s)) / (nsteps * self.model.opt.timestep)}
            self.step(velocities, video=video, label=f"part {fragment} | {phase}")
        body = self.bodies[fragment]
        qpos = self.model.jnt_qposadr[self.model.body_jntadr[body]]
        self.phases.append({
            "fragment": fragment, "phase": phase, "start_s": before, "end_s": float(self.data.time),
            "command_xyz_m": self.commands[fragment].tolist(),
            "actual_xyz_m": self.data.qpos[qpos:qpos+3].tolist(),
        })

    def hold(self, seconds, *, enabled=True, video=None, label=""):
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.step(hold=enabled, video=video, label=label)

    def errors(self):
        mujoco.mj_forward(self.model, self.data)
        errors = {}
        for fragment, body in self.bodies.items():
            pose = self.goal[fragment]
            measured = self.data.xmat[body].reshape(3, 3)
            errors[fragment] = {
                "translation_m": float(np.linalg.norm(self.data.xpos[body] - pose[:3, 3])),
                "rotation_rad": float(Rotation.from_matrix(measured @ pose[:3, :3].T).magnitude()),
            }
        return errors

    def terminal_score(self, criteria, *, refresh=True):
        if refresh:
            mujoco.mj_forward(self.model, self.data)
        ids = tuple(self.bodies)
        poses = np.repeat(np.eye(4)[None], len(ids), axis=0)
        velocities = np.zeros((len(ids), 6))
        for index, identifier in enumerate(ids):
            body = self.bodies[identifier]
            poses[index, :3, :3] = self.data.xmat[body].reshape(3, 3)
            poses[index, :3, 3] = self.data.xpos[body]
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                     body, velocities[index], 0)
        contacts = [
            (self.sdf_geoms[int(c.geom[0])], self.sdf_geoms[int(c.geom[1])], float(c.dist))
            for c in self.data.contact if all(int(g) in self.sdf_geoms for g in c.geom)
        ]
        return evaluate_assembly(
            ids, self.anchor, poses, np.stack([self.goal[identifier] for identifier in ids]),
            np.roll(velocities, 3, axis=1), contacts, (), criteria,
            weld_residuals=self.manager.weld_residuals(),
        )

    def release_score(self, criteria, video):
        dt = self.model.opt.timestep
        started = float(self.data.time)
        max_steps = round(1.2 / dt)
        since = None
        consecutive = 0.
        self.data.xfrc_applied[:] = 0.
        for _ in range(max_steps):
            stamp = float(self.data.time)
            before = self.step(hold=False, video=video, label="all fixture forces off",
                               score_criteria=criteria)
            since = (stamp if since is None else since) if before["at_goal"] else None
            if since is not None and self.data.time - since + 1e-12 >= criteria.dwell_s:
                if self.terminal_score(criteria)["at_goal"]:
                    break
                since = None
        terminal = self.terminal_score(criteria)
        if terminal["at_goal"] and since is not None:
            consecutive = float(self.data.time) - since
        return {
            "criteria": vars(criteria),
            "released_s": float(self.data.time) - started,
            "consecutive_success_s": consecutive,
            "terminal": terminal,
            "accepted": consecutive + 1e-12 >= criteria.dwell_s,
        }


def run_fixture(bundle, goals, moves, *, video_path=None, config=None):
    """Run the selected order from a separated initialization under native dynamics."""
    before = perf_counter()
    config = config or AttachmentConfig()
    criteria = AssemblyCriteria(require_release=True)
    mates = infer_mates(bundle)
    if not mates:
        raise ValueError("No verified source mating patches were found")
    # Start all loose parts at noncontacting calibration stands. Held parts
    # receive just force and torque commands, and assembly members receive none.
    loose = [part for part in bundle.fragments if part.id != bundle.anchor_id]
    if len(loose) == 3:
        parking_sites = ((.28, -.41, 1.20), (.91, -.37, 1.20), (.88, .30, 1.20))
    else:
        angles = np.arange(len(loose)) * (2 * np.pi / len(loose)) - 2.30
        parking_sites = np.c_[.60 + .48*np.cos(angles), .56*np.sin(angles), np.full(len(loose), 1.20)]
    parking = {part.id: np.array(site) for part, site in zip(loose, parking_sites, strict=True)}
    fixture = _Fixture(bundle, goals, parking, mates, config)
    order = [fragment for fragment, _, _ in moves]
    failure = None
    per_stage = []
    with _Video(fixture.model, video_path) if video_path else nullcontext() as video:
        fixture.hold(.10, video=video, label="separated initialization")
        for fragment, direction, distance in moves:
            outward = np.asarray(direction)
            target = fixture.goal[fragment][:3, 3]
            outside = target + outward * distance
            start_hover = parking[fragment].copy()
            start_hover[2] = 1.48
            end_hover = outside.copy()
            end_hover[2] = 1.48
            fixture.move(fragment, start_hover, .30, "raise", video)
            fixture.move(fragment, end_hover, .34, "translate above workcell", video)
            fixture.move(fragment, outside, .18, "stage", video)
            fixture.move(fragment, target + outward * .009, .11, "approach", video)
            fixture.move(fragment, target + outward * .0004, .017, "slow seat", video)
            fixture.hold(.20, video=video, label=f"part {fragment} | qualification dwell")
            if fragment not in fixture.attached:
                fixture.move(fragment, target - outward * .00015, .006, "light seating load", video)
                fixture.hold(.26, video=video, label=f"part {fragment} | qualification retry")
            per_stage.append({
                "fragment": fragment, "attach_observed": fragment in fixture.attached,
                "errors": fixture.errors(), "active_pairs": fixture.manager.active_pairs,
            })
            if fragment not in fixture.attached:
                failure = f"fragment {fragment} did not attach"
                break
        pre_release = fixture.errors()
        release = fixture.release_score(criteria, video) if failure is None else None
        post_release = fixture.errors()
    warnings = sum(int(row.number) for row in fixture.data.warning)
    attached_all = len(fixture.attached) == len(bundle.fragments)
    pose_pass = bool(release and release["terminal"]["geometric_success"])
    return {
        "scope": "force/torque fixture replay with original assets and a fixed anchor",
        "order": order,
        "mating_pairs": [pair.ids for pair in mates],
        "fixture_failure": failure,
        "connected_after_force_release": attached_all,
        "goal_pose_pass_after_force_release": pose_pass,
        "released_terminal": release,
        "pre_release_goal_error": pre_release,
        "post_release_goal_error": post_release,
        "individual_insertions": per_stage,
        "active_pairs": fixture.manager.active_pairs,
        "events": fixture.manager.events,
        "weld_residuals": {"_".join(map(str, ids)): row for ids, row in fixture.manager.weld_residuals().items()},
        "motion_phases": fixture.phases,
        "max_fragment_penetration_m": fixture.fragment_penetration_max,
        "max_table_penetration_m": fixture.table_penetration_max,
        "max_fixture_force_n": fixture.max_force,
        "physics_warnings": warnings,
        "physics_s": float(fixture.data.time),
        "wall_s": perf_counter() - before,
        "config": vars(config),
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("audit", type=Path, help="Original Assembly Sim audit containing numerical witnesses")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--order", action="append", help="Comma-separated IDs, defaults to all complete witnesses")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=False)
    bundle = load_bundle(args.bundle)
    audit = json.loads(args.audit.read_text())
    if audit["anchor"] != bundle.anchor_id or sorted(audit["ids"]) != sorted(f.id for f in bundle.fragments):
        parser.error("Audit fragment identities and anchor must agree with the imported bundle")
    paths = audited_paths(audit)
    chosen = [tuple(map(int, order.split(","))) for order in args.order] if args.order else list(paths)
    if not chosen or any(order not in paths for order in chosen):
        parser.error("Every selected order needs a complete preexisting direction witness")
    _, goals = layout(bundle, 42, replay=True)
    for order in chosen:
        label = "-".join(map(str, order))
        result = run_fixture(bundle, goals, paths[order],
                             video_path=args.output / f"order-{label}.mp4" if args.video else None)
        (args.output / f"order-{label}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"{label} attached {len(result['active_pairs'])} welds, "
              f"goal={result['goal_pose_pass_after_force_release']}, wall={result['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
