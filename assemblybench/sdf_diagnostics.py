"""Isolated contact-search and octree accuracy probes for an imported bundle."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .assets import layout, load_bundle
from .scene import TABLE_HALF_XY, TABLE_XY, TABLE_Z, fragment_body, fragment_name
from .sdf import configure_sdf, quality_report, verify_compiled


SEARCH_BUDGETS = ((8, 5), (20, 10), (40, 10), (80, 20), (120, 30))
PENETRATIONS_M = (-.001, 0., .00025, .0005, .001, .003)


def _vector(values):
    return " ".join(f"{value:.17g}" for value in values)


def _quaternion(matrix):
    return Rotation.from_matrix(matrix).as_quat(scalar_first=True)


def _model(bundle, initial, table_shape, table_priority):
    root = ET.fromstring("""
      <mujoco>
        <option timestep=".002" integrator="implicitfast" cone="elliptic" iterations="80" impratio="10"/>
        <asset/>
        <worldbody/>
      </mujoco>
    """)
    world = root.find("worldbody")
    thickness = .025 if table_shape == "box" else 0.
    ET.SubElement(
        world, "geom", name="table", type=table_shape,
        pos=_vector((*TABLE_XY, TABLE_Z - thickness)),
        size=_vector((*TABLE_HALF_XY, .025)), friction=".85 .008 .0002", condim="4", solref=".008 1",
        priority=str(table_priority),
    )
    for fragment, pose in zip(bundle.fragments, initial, strict=True):
        fragment_body(
            world, root.find("asset"), fragment, pose, fragment.id == bundle.anchor_id,
            (.7, .5, .3, 1),
        )
    configure_sdf(root.find("option"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    verify_compiled(model, [fragment.id for fragment in bundle.fragments])
    return model


def _write_pose(model, data, body, position, rotation):
    quaternion = _quaternion(rotation)
    if (mocap := model.body_mocapid[body]) >= 0:
        data.mocap_pos[mocap] = position
        data.mocap_quat[mocap] = quaternion
    else:
        qpos = model.jnt_qposadr[model.body_jntadr[body]]
        data.qpos[qpos:qpos + 3] = position
        data.qpos[qpos + 3:qpos + 7] = quaternion


def _table_probes(model, data, fragments, initial, anchor_id):
    table = model.geom("table").id
    report = []
    for penetration in PENETRATIONS_M:
        stamp = perf_counter()
        depths = []
        for fragment, pose in zip(fragments, initial, strict=True):
            if fragment.id == anchor_id:
                continue
            body = model.body(fragment_name(fragment.id)).id
            geom = model.geom(f"fragment_sdf_{fragment.id}").id
            for angle in np.pi * np.array((0., .13, .31, .47)):
                mujoco.mj_resetData(model, data)
                # Isolate one pair. Suppress other bodies' broad-phase matches by
                # assigning them separated offline test start states.
                for index, other in enumerate(fragments):
                    other_body = model.body(fragment_name(other.id)).id
                    _write_pose(model, data, other_body, (0., 0., 2. + index), np.eye(3))
                rotation = Rotation.from_rotvec((0., 0., angle)).as_matrix() @ pose[:3, :3]
                bottom = float((fragment.vertices @ rotation[2]).min())
                position = (*TABLE_XY, TABLE_Z - bottom - penetration)
                _write_pose(model, data, body, position, rotation)
                mujoco.mj_forward(model, data)
                matches = [
                    contact.dist for contact in data.contact
                    if {contact.geom1, contact.geom2} == {table, geom}
                ]
                depths.append(-min(matches) if matches else None)
        hits = [depth for depth in depths if depth is not None]
        report.append({
            "geometric_penetration_m": penetration, "trials": len(depths),
            "detected": len(hits), "max_reported_depth_m": max(hits, default=None),
            "elapsed_s": perf_counter() - stamp,
        })
    return report


def _settle(model, data, fragments, anchor_id):
    mujoco.mj_resetData(model, data)
    stamp = perf_counter()
    mujoco.mj_step(model, data, nstep=500)
    elapsed = perf_counter() - stamp
    mujoco.mj_forward(model, data)
    settled = []
    for fragment in fragments:
        if fragment.id == anchor_id:
            continue
        body = model.body(fragment_name(fragment.id)).id
        joint = model.body_jntadr[body]
        qpos = model.jnt_qposadr[joint]
        dof = model.jnt_dofadr[joint]
        bottom = (fragment.vertices @ data.xmat[body, 6:9]).min() + data.xpos[body, 2]
        settled.append({
            "id": fragment.id, "lowest_vertex_relative_to_table_m": float(bottom - TABLE_Z),
            "translation_from_start_m": float(np.linalg.norm(
                data.qpos[qpos:qpos + 3] - model.qpos0[qpos:qpos + 3],
            )),
            "linear_speed_m_s": float(np.linalg.norm(data.qvel[dof:dof + 3])),
        })
    return {"cpu_wall_s": elapsed, "physics_s": 1., "fragments": settled}


def _target_contacts(model, data, fragments, goals):
    """Contact candidates at exact GT poses before dynamics, in an isolated probe."""
    mujoco.mj_resetData(model, data)
    geom_ids = {}
    for fragment, pose in zip(fragments, goals, strict=True):
        body = model.body(fragment_name(fragment.id)).id
        geom_ids[model.geom(f"fragment_sdf_{fragment.id}").id] = fragment.id
        _write_pose(model, data, body, pose[:3, 3], pose[:3, :3])
    mujoco.mj_forward(model, data)
    pairs = {}
    for contact in data.contact:
        if contact.geom1 in geom_ids and contact.geom2 in geom_ids:
            pair = tuple(sorted((geom_ids[contact.geom1], geom_ids[contact.geom2])))
            pairs.setdefault(pair, []).append(float(contact.dist))
    return [
        {"ids": list(pair), "count": len(distances), "minimum_contact_distance_m": min(distances)}
        for pair, distances in sorted(pairs.items())
    ]


def run_probe(bundle, *, seed=1729, samples=256, replay=False, table_shape="box",
              table_priority=1, budgets=SEARCH_BUDGETS):
    """Measure original-mesh SDF accuracy and contact-search cost without a robot."""
    initial, goals = layout(bundle, seed, replay=replay)
    stamp = perf_counter()
    model = _model(bundle, initial, table_shape, table_priority)
    compile_elapsed = perf_counter() - stamp
    data = mujoco.MjData(model)
    accuracy = [
        quality_report(model, fragment.id, fragment.vertices, fragment.faces, samples=samples, seed=seed)
        for fragment in bundle.fragments
    ] if samples else []
    sweep = []
    for points, iterations in budgets:
        model.opt.sdf_initpoints, model.opt.sdf_iterations = points, iterations
        sweep.append({
            "initpoints": points, "iterations": iterations,
            "table_probes": _table_probes(model, data, bundle.fragments, initial, bundle.anchor_id),
            "settling": _settle(model, data, bundle.fragments, bundle.anchor_id),
            "fragment_contacts_at_gt": _target_contacts(model, data, bundle.fragments, goals),
        })
    return {
        "mujoco": mujoco.__version__, "seed": seed, "legacy_layout": replay, "table_shape": table_shape,
        "table_priority": table_priority,
        "mujoco_compile_wall_s": compile_elapsed, "quality": accuracy, "search_sweep": sweep,
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="AssemblyBench fragment bundle")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replay", action="store_true", help="Use the imported Isaac layout if present")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--samples", type=int, default=256, help="Accuracy samples per stratum, or 0 to skip")
    parser.add_argument("--table", choices=("box", "plane"), default="box")
    parser.add_argument("--table-priority", type=int, choices=(0, 1), default=1)
    args = parser.parse_args(argv)
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run_probe(
        load_bundle(args.bundle), seed=args.seed, replay=args.replay,
        samples=args.samples, table_shape=args.table, table_priority=args.table_priority,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
