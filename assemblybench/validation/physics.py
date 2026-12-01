"""Measure collision, settling, and render throughput on the pinned engine."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

from ..assets import layout, load_bundle
from ..robot import build_robot
from ..scene import TABLE_XY, TABLE_Z, numbers
from ..scene import fragment_body, fragment_name, workcell
from ..sdf import configure_sdf, verify_compiled


def contact_kind(left, right):
    roles = {left, right}
    if left == right == "fragment":
        return "fragment_fragment"
    if roles == {"table", "fragment"}:
        return "fragment_table"
    if "fragment" in roles and any(role.endswith("_hand") for role in roles):
        return "fragment_finger"
    if roles == {"left_arm", "right_arm"}:
        return "arm_arm"
    if roles == {"left_hand", "right_hand"}:
        return "hand_hand"
    robot = {"left_arm", "right_arm", "left_hand", "right_hand", "stand"}
    if roles <= robot:
        return "robot_self"
    if roles & robot:
        return "robot_environment"
    return "other"


def _robot_contact_roles(model, rig):
    by_body = {0: "environment"}
    for side in ("left", "right"):
        by_body[model.body(f"{side}_arm_base").id] = f"{side}_arm"
        by_body.update({i: f"{side}_hand" for i in rig.hand_body_ids(model, side)})
    by_body[model.body("base_link").id] = "stand"
    for body in range(1, model.nbody):
        parent = int(model.body_parentid[body])
        by_body.setdefault(body, by_body.get(parent, "environment"))
    geoms = {}
    for i, body in enumerate(model.geom_bodyid):
        name = model.geom(i).name
        if name.startswith("fragment_sdf_"):
            geoms[i] = "fragment"
        elif name == "tabletop":
            geoms[i] = "table"
        else:
            geoms[i] = by_body[int(body)]
    return geoms


def _native_contacts(model, data, roles):
    for index, contact in enumerate(data.contact):
        left, right = (int(geom) for geom in contact.geom)
        if left < 0 or right < 0:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        yield {
            "kind": contact_kind(roles[left], roles[right]),
            "geoms": [model.geom(i).name for i in (left, right)],
            "position_m": contact.pos.tolist(),
            "distance_m": float(contact.dist),
            "normal_force_n": float(force[0]),
        }


def _mesh_sample(fragment, samples, rng):
    mesh = trimesh.Trimesh(fragment.vertices, fragment.faces, process=False)
    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=rng)
    return mesh, points


def geometric_pair_clearance(left, right, left_pose, right_pose, *, samples=256, seed=0):
    """Bidirectional sampled proximity to the *original* triangle surfaces."""
    rng = np.random.default_rng(seed)
    shapes = [_mesh_sample(fragment, samples, rng) for fragment in (left, right)]
    distances = []
    for i, (target_pose, query_pose) in enumerate(((left_pose, right_pose), (right_pose, left_pose))):
        relative = np.linalg.solve(target_pose, query_pose)
        query = shapes[1-i][1] @ relative[:3, :3].T + relative[:3, 3]
        for start in range(0, len(query), 64):
            distances.append(trimesh.proximity.signed_distance(shapes[i][0], query[start:start+64]))
    distance = np.concatenate(distances)
    # Trimesh's exact-surface convention allows small positive roundoff.
    penetration = distance[distance > 1e-7]
    return {
        "samples": len(distance),
        "sampled_minimum_surface_distance_m": float(np.abs(distance).min()),
        "sampled_maximum_penetration_m": float(penetration.max(initial=0.)),
        "sampled_penetrating_points": len(penetration),
        "sampled_surface_points_within_0p25mm": int(np.count_nonzero(np.abs(distance) <= .00025)),
    }


def _isolated_model(fragments, poses, *, anchor_id=None, timestep=.002, iterations=80,
                    sdf_budget=(80, 20), friction=.85, solref=.008):
    root = ET.fromstring('<mujoco><option integrator="implicitfast" cone="elliptic" impratio="10"/><asset/><worldbody/></mujoco>')
    option = root.find("option")
    option.attrib.update(timestep=str(timestep), iterations=str(iterations))
    configure_sdf(option, initpoints=sdf_budget[0], iterations=sdf_budget[1])
    world, asset = workcell(root)
    table = world.find("geom[@name='tabletop']")
    table.set("friction", numbers((friction, .008, .0002)))
    table.set("solref", numbers((solref, 1)))
    for fragment, pose in zip(fragments, poses, strict=True):
        fragment_body(world, asset, fragment, pose, fragment.id == anchor_id, (.70, .43, .22, 1.))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    verify_compiled(model, [part.id for part in fragments])
    return model


def gt_probe(bundle, goal_poses, *, samples=256):
    """Inspect all target-pose pairs before any dynamics or attachment."""
    model = _isolated_model(bundle.fragments, goal_poses, anchor_id=bundle.anchor_id)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geoms = {part.id: model.geom(f"fragment_sdf_{part.id}").id for part in bundle.fragments}
    report = []
    for i, j in combinations(range(len(bundle.fragments)), 2):
        left, right = bundle.fragments[i], bundle.fragments[j]
        wanted = {geoms[left.id], geoms[right.id]}
        candidate = [float(c.dist) for c in data.contact if set(c.geom) == wanted]
        report.append({
            "ids": [left.id, right.id],
            "native_contact_count": len(candidate),
            "native_maximum_penetration_m": max((max(0., -d) for d in candidate), default=0.),
            **geometric_pair_clearance(left, right, goal_poses[i], goal_poses[j], samples=samples),
        })
    return report


def drop_trial(fragment, rotation, *, speed_m_s, seconds=.58, timestep=.002, iterations=80,
               sdf_budget=(80, 20), friction=.85, solref=.008, _model=None):
    """Apply initial downward velocity, then freely integrate native table impact."""
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = (*TABLE_XY, TABLE_Z + .06 - float((fragment.vertices @ rotation[2]).min()))
    model = _model or _isolated_model(
        [fragment], [pose], timestep=timestep, iterations=iterations, sdf_budget=sdf_budget,
        friction=friction, solref=solref,
    )
    if _model is not None:
        model.opt.timestep = timestep
        model.opt.iterations = iterations
        model.opt.sdf_initpoints, model.opt.sdf_iterations = sdf_budget
        table_geom = model.geom("tabletop").id
        model.geom_friction[table_geom, 0] = friction
        model.geom_solref[table_geom, 0] = solref
    data = mujoco.MjData(model)
    body = model.body(fragment_name(fragment.id)).id
    joint = model.body_jntadr[body]
    qpos = model.jnt_qposadr[joint]
    dof = model.jnt_dofadr[joint]
    data.qpos[qpos:qpos+7] = np.r_[pose[:3, 3], Rotation.from_matrix(rotation).as_quat(scalar_first=True)]
    data.qvel[dof+2] = -speed_m_s
    table = model.geom("tabletop").id
    collider = model.geom(f"fragment_sdf_{fragment.id}").id
    expected_pair = {table, collider}
    steps = round(seconds / timestep)
    settled_start = max(0, steps - round(.15 / timestep))
    first = None
    deepest = 0.
    heights = []
    speeds = []
    supports = []
    traversed = False
    start = perf_counter()
    mujoco.mj_forward(model, data)
    for step in range(steps):
        mujoco.mj_step(model, data)
        current = data.qpos[qpos:qpos+7]
        rot = Rotation.from_quat(current[3:], scalar_first=True).as_matrix()
        world_z = fragment.vertices @ rot[2] + current[2]
        distances = [c.dist for c in data.contact if set(c.geom) == expected_pair]
        if distances:
            if first is None:
                first = step * timestep
            deepest = max(deepest, -min(distances))
        traversed |= bool(world_z.max() < TABLE_Z - .05)
        if step >= settled_start:
            heights.append(world_z.min() - TABLE_Z)
            speeds.append(np.linalg.norm(data.qvel[dof:dof+3]))
            supports.append(bool(distances))
    return {
        "speed_m_s": speed_m_s,
        "timestep_s": timestep,
        "solver_iterations": iterations,
        "sdf_budget": list(sdf_budget),
        "table_friction": friction,
        "table_solref_s": solref,
        "first_contact_s": first,
        "max_native_penetration_m": float(deepest),
        "settled_lowest_vertex_mean_m": float(np.mean(heights)),
        "settled_lowest_vertex_jitter_m_stddev": float(np.std(heights)),
        "settled_speed_m_s_rms": float(np.sqrt(np.mean(np.square(speeds)))),
        "settled_contact_fraction": float(np.mean(supports)),
        "tunneled": traversed,
        "warning_counts": sum(int(w.number) for w in data.warning),
        "wall_s": perf_counter() - start,
        "physics_s": float(data.time),
    }


def drop_sweep(bundle, poses):
    i = next(i for i, part in enumerate(bundle.fragments) if part.id != bundle.anchor_id)
    fragment, pose = bundle.fragments[i], poses[i]
    model = _isolated_model([fragment], [pose])
    variants = [
        ("baseline", {}), ("half_timestep", {"timestep": .001}),
        ("double_timestep", {"timestep": .004}),
        ("lower_search", {"sdf_budget": (40, 10)}),
        ("higher_search", {"sdf_budget": (120, 30)}),
        ("40_solver_iterations", {"iterations": 40}),
        ("120_solver_iterations", {"iterations": 120}),
        ("low_friction", {"friction": .5}),
        ("high_friction", {"friction": 1.1}),
        ("harder_table", {"solref": .004}),
        ("softer_table", {"solref": .012}),
    ]
    trials = [
        {"variant": label, **drop_trial(fragment, pose[:3, :3], speed_m_s=speed, _model=model, **options)}
        for label, options in variants for speed in (.15, 1., 2.5, 5.)
    ]
    return {"fragment_id": fragment.id, "trials": trials}


def _robot_probe(samples, seed):
    root, rig = build_robot()
    world, _ = workcell(root)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Ensure the screen accounts for the workcell floor and table.
    assert world.find("geom[@name='tabletop']") is not None
    data = mujoco.MjData(model)
    roles = _robot_contact_roles(model, rig)
    dofs = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    limits = model.actuator_ctrlrange
    home = rig.home_targets(model)
    rng = np.random.default_rng(seed)
    positions = rng.uniform(limits[:, 0], limits[:, 1], size=(samples, model.nu))
    counts = Counter()
    worst = {}
    at_home = []
    for index, qpos in enumerate(np.vstack((home[None, :], positions))):
        data.qpos[dofs] = qpos
        mujoco.mj_forward(model, data)
        pairs = set()
        for contact in data.contact:
            kind = contact_kind(*(roles[int(g)] for g in contact.geom))
            pairs.add(kind)
            detail = {
                "sample": index,
                "geoms": [model.geom(int(g)).name for g in contact.geom],
                "distance_m": float(contact.dist),
                "actuator_order_radians": qpos.tolist(),
            }
            if kind not in worst or detail["distance_m"] < worst[kind]["distance_m"]:
                worst[kind] = detail
        counts.update(pairs)
        if index == 0:
            at_home = sorted(pairs)
    return {"random_postures": samples, "samples_with_contact": dict(counts), "home": at_home, "worst": worst}


class ContactRenderer:
    """Show physical colliders, native contact markers and force arrows in a diagnostic view."""

    def __init__(self, model, camera="table", width=640, height=480):
        self.model = model
        self.camera = camera
        self.renderer = mujoco.Renderer(model, width=width, height=height)
        self.option = mujoco.MjvOption()
        self.option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        self.option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        self.option.geomgroup[3] = 1
        self.visuals = [i for i in range(model.ngeom) if model.geom(i).name.startswith("fragment_visual_")]
        self.colliders = [i for i in range(model.ngeom) if model.geom(i).name.startswith("fragment_sdf_")]

    def draw(self, data):
        affected = self.visuals + self.colliders
        colors = self.model.geom_rgba[affected].copy()
        try:
            self.model.geom_rgba[self.visuals, 3] = .0
            self.model.geom_rgba[self.colliders] = (.20, .62, .85, .78)
            self.renderer.update_scene(data, camera=self.camera, scene_option=self.option)
            return self.renderer.render()
        finally:
            self.model.geom_rgba[affected] = colors

    def close(self):
        self.renderer.close()


def _env(bundle, *, seed, replay, warmup, steps, fixed_anchor=False):
    from ..environment import Environment, EnvironmentConfig

    return Environment.for_validation(
        bundle, config=EnvironmentConfig(seed=seed, replay=replay, warmup_s=warmup, max_steps=steps,
                                         width=320, height=240, fixed_anchor=fixed_anchor),
        archived_reset=replay,
    )


def _time_modes(bundle, *, seed, replay, steps):
    rows = []
    with _env(bundle, seed=seed, replay=replay, warmup=1., steps=steps) as env:
        for mode in ("state_only", "one_rgb", "four_rgb_depth"):
            env.reset(images=False)
            action = env.data.ctrl.copy()
            if mode == "one_rgb":
                env.render("overview", rgb=True, depth=False)
            elif mode == "four_rgb_depth":
                env.observe(images=True)
            start = perf_counter()
            count = 0
            for _ in range(steps):
                _, _, done, truncated, _ = env.step(action, images=mode == "four_rgb_depth")
                if mode == "one_rgb":
                    env.render("overview", rgb=True, depth=False)
                count += 1
                if done or truncated:
                    break
            elapsed = perf_counter() - start
            rows.append({
                "mode": mode, "ticks": count, "wall_s": elapsed, "control_steps_s": count / elapsed,
                "simulated_seconds_per_wall_second": float(env.data.time) / elapsed,
                "renderer_size_px": [320, 240],
            })
    return rows


def _fingertip_trace(bundle, trace, *, output=None, seed=0):
    actions = np.load(trace, allow_pickle=False)
    maxima = {}
    peak = []
    with _env(bundle, seed=seed, replay=True, warmup=.3, steps=len(actions), fixed_anchor=True) as env:
        env.reset()
        roles = _robot_contact_roles(env.model, env.rig)
        renderer = ContactRenderer(env.model, width=720, height=480) if output is not None else None
        try:
            for index, action in enumerate(actions, 1):
                _, _, done, truncated, _ = env.step(action)
                rows = list(_native_contacts(env.model, env.data, roles))
                for row in rows:
                    kind = row["kind"]
                    if kind not in maxima or row["normal_force_n"] > maxima[kind]["normal_force_n"]:
                        maxima[kind] = {"tick": index, **row}
                fingers = [row for row in rows if row["kind"] == "fragment_finger" and
                           row["normal_force_n"] > 0]
                if len(fingers) > len(peak):
                    peak = fingers
                    if renderer is not None:
                        Image.fromarray(renderer.draw(env.data)).save(output / "native_fingertip_contact.png")
                if done or truncated:
                    break
        finally:
            if renderer is not None:
                renderer.close()
    return {"ticks": index, "peak_force_bearing_fingertip_contacts": peak,
            "maximum_force_contact_by_kind": maxima}


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timing-ticks", type=int, default=40)
    parser.add_argument("--robot-postures", type=int, default=500)
    parser.add_argument("--clearance-samples", type=int, default=256)
    parser.add_argument("--section", action="append", choices=("timing", "drop", "robot", "gt"))
    parser.add_argument("--finger-trace", type=Path)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = load_bundle(args.bundle)
    start_poses, goals = layout(bundle, args.seed, replay=args.replay)
    if min(args.clearance_samples, args.timing_ticks) < 1 or args.robot_postures < 0:
        parser.error("Clearance samples and timing ticks must be positive, and robot postures nonnegative")
    report = {"mujoco": mujoco.__version__, "bundle_sha256": bundle.bundle_hash, "seed": args.seed}
    path = args.output / "physics.json"
    sections = set(args.section or ("gt", "drop", "robot", "timing"))
    for key, name, run in (
        ("drop", "drop_sweep", lambda: drop_sweep(bundle, start_poses)),
        ("robot", "robot_collision_screen", lambda: _robot_probe(args.robot_postures, args.seed)),
        ("timing", "throughput", lambda: _time_modes(bundle, seed=args.seed, replay=args.replay, steps=args.timing_ticks)),
        ("gt", "gt_clearance", lambda: gt_probe(bundle, goals, samples=args.clearance_samples)),
    ):
        if key in sections:
            report[name] = run()
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(f"{name} recorded", flush=True)
    if args.finger_trace:
        report["fingertip_trace"] = _fingertip_trace(bundle, args.finger_trace, output=args.output)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
