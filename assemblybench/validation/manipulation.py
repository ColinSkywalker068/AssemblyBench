"""Replay an embodied stock-servo manipulation trace in a trusted process."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..environment import Environment, EnvironmentConfig
from ..scene import TABLE_Z


def _row(model, data, fragment, shape, hand_geoms, wrist_sites):
    body = model.body(f"fragment_{fragment.id}").id
    geom = model.geom(f"fragment_sdf_{fragment.id}").id
    table = model.geom("tabletop").id
    touches = {side: {} for side in hand_geoms}
    normal_loads = {side: np.zeros((2, 3)) for side in hand_geoms}
    table_force = 0.0
    penetration = 0.0
    load = np.empty(6)
    for index, contact in enumerate(data.contact):
        left, right = (int(g) for g in contact.geom)
        if geom not in (left, right):
            continue
        other = right if left == geom else left
        penetration = max(penetration, -float(contact.dist))
        if contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, index, load)
        if other == table:
            table_force += max(0, load[0])
        for side, members in hand_geoms.items():
            if other in members and load[0] >= .001:
                name = model.geom(other).name or str(other)
                touches[side][name] = max(touches[side].get(name, 0.0), float(load[0]))
                is_thumb = name.startswith(f"{side}_thumb_")
                is_finger = name.startswith(tuple(f"{side}_{digit}_" for digit in ("index", "middle", "ring", "pinky")))
                if is_thumb or is_finger:
                    normal = contact.frame[:3] if geom == right else -contact.frame[:3]
                    normal_loads[side][0 if is_thumb else 1] += normal * load[0]

    current_rotation = data.xmat[body].reshape(3, 3)
    current_position = data.xpos[body]
    clearance = (shape @ current_rotation[2] + current_position[2]).min() - TABLE_Z
    return {
        "time_s": float(data.time),
        "position": current_position.tolist(),
        "quaternion_wxyz": data.xquat[body].tolist(),
        "wrist_relative_positions": {
            side: ((current_position - data.site_xpos[site]) @ data.site_xmat[site].reshape(3, 3)).tolist()
            for side, site in wrist_sites.items()
        },
        "hands_normal_force_N": touches,
        "thumb_finger_normal_cosine": {
            side: float(loads[0] @ loads[1] / np.linalg.norm(loads, axis=1).prod())
            if np.linalg.norm(loads, axis=1).prod() > 0 else None
            for side, loads in normal_loads.items()
        },
        "table_normal_force_N": float(table_force),
        "min_vertex_clearance_m": float(clearance),
        "max_native_penetration_m": penetration,
    }


def _longest_run(mask):
    longest = length = 0
    for value in mask:
        length = length + 1 if value else 0
        longest = max(longest, length)
    return longest


def _opposing_digits(row, side):
    geoms = row["hands_normal_force_N"][side]
    thumb = any(name.startswith(f"{side}_thumb_") for name in geoms)
    fingers = any(name.startswith(tuple(f"{side}_{finger}_" for finger in ("index", "middle", "ring", "pinky")))
                  for name in geoms)
    normal_cosine = row["thumb_finger_normal_cosine"][side]
    return thumb and fingers and normal_cosine is not None and normal_cosine < -.25


def summarize(rows, dt, *, giver="right", receiver="left"):
    """Grade directly from archived measurements, preserving failed phases."""
    air = np.asarray([row["min_vertex_clearance_m"] > .02 and row["table_normal_force_N"] < .01 for row in rows])
    holding = {side: np.asarray([_opposing_digits(row, side) for row in rows]) for side in (giver, receiver)}
    lifted = air & holding[giver]
    both = lifted & holding[receiver]
    receiver_only = air & holding[receiver] & np.asarray([not row["hands_normal_force_N"][giver] for row in rows])
    overlap = False
    uninterrupted_transfer = []
    for mutual, receiving, released_giver in zip(both, air & holding[receiver], receiver_only, strict=True):
        overlap = receiving and (overlap or mutual)
        uninterrupted_transfer.append(overlap and released_giver)
    handover = _longest_run(uninterrupted_transfer) * dt
    stable = np.asarray([row["stage"] == "hold" for row in rows]) & lifted
    offsets = np.array([row["wrist_relative_positions"][giver] for row in rows])
    jitter = float(np.ptp(offsets[stable], axis=0).max()) if np.count_nonzero(stable) > 1 else None
    rotation = None
    lift_indexes = np.flatnonzero(lifted)
    rotate_indexes = [i for i in lift_indexes if rows[i]["stage"] == "rotate"]
    if rotate_indexes:
        baseline = Rotation.from_quat(rows[rotate_indexes[0]]["quaternion_wxyz"], scalar_first=True)
        frames = Rotation.from_quat([rows[index]["quaternion_wxyz"] for index in rotate_indexes], scalar_first=True)
        rotation = float((frames * baseline.inv()).magnitude().max())
    no_touch = np.asarray([not any(row["hands_normal_force_N"].values()) for row in rows])
    supported = np.asarray([row["table_normal_force_N"] >= .01 and row["stage"] == "release" for row in rows])
    after_air = int(lift_indexes[0]) if len(lift_indexes) else len(rows)
    release_dwell = _longest_run((no_touch & supported)[after_air:]) * dt
    grasp_dwell = _longest_run(holding[giver]) * dt
    lift_dwell = _longest_run(lifted) * dt
    return {
        "opposing_digit_contact_dwell_s": grasp_dwell,
        "airborne_pinch_dwell_s": lift_dwell,
        "peak_mesh_clearance_m": max(row["min_vertex_clearance_m"] for row in rows),
        "held_relative_position_span_m": jitter,
        "rotation_while_pinch_holding_rad": rotation,
        "released_table_support_dwell_s": release_dwell,
        "overlapping_bimanual_pinch_dwell_s": _longest_run(both) * dt,
        "receiver_only_airborne_pinch_dwell_s": handover,
        "max_native_penetration_m": max(row["max_native_penetration_m"] for row in rows),
        "grasp": grasp_dwell >= .25,
        "lift": lift_dwell >= .25,
        "rotate": rotation is not None and rotation >= .2,
        "release": release_dwell >= .25,
        "handover": handover >= .25,
    }


def _video_pipe(output, width, height, dt):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("--video requires ffmpeg on PATH")
    return subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-video_size", f"{width}x{height}", "-r", str(1 / dt), "-i", "pipe:0",
         "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(output)],
        stdin=subprocess.PIPE,
    )


def replay(bundle, trace, *, video=None):
    """Run only 58-dimensional joint actions, with no object controls or bonds."""
    with np.load(trace, allow_pickle=False) as archive:
        actions = archive["actions"]
        labels = archive["stages"]
        seed = int(archive["seed"])
        fragment_id = int(archive["fragment_id"])
    if actions.ndim != 2 or actions.shape[1] != 58 or labels.shape != actions.shape[:1] or not len(actions):
        raise ValueError("Expected shape (steps, 58), with one stage label per action")
    config = EnvironmentConfig(
        seed=seed, fixed_anchor=True, attachment_enabled=False, max_steps=len(actions) + 1,
        width=960, height=720,
    )
    rows = []
    with Environment.for_validation(bundle, config=config, archived_reset=True) as env:
        env.reset()
        model, data = env.model, env.data
        fragment = next(fragment for fragment in env.bundle.fragments if fragment.id == fragment_id)
        hands = {}
        for side in ("right", "left"):
            bodies = env.rig.hand_body_ids(model, side)
            hands[side] = {i for i, body in enumerate(model.geom_bodyid) if body in bodies}
        sites = {side: model.site(env.rig.wrist_sites[side]).id for side in hands}
        if model.neq:
            raise RuntimeError("Manipulation validation requires no weld constraints")
        recorder = _video_pipe(video, config.width, config.height, env.control_dt * 2) if video else None
        start = perf_counter()
        try:
            for index, (action, label) in enumerate(zip(actions, labels, strict=True)):
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    raise RuntimeError("Manipulation trace exceeded the episode boundary")
                if np.any(data.xfrc_applied) or np.any(data.qfrc_applied) or np.any(data.eq_active):
                    raise RuntimeError("Manipulation requires stock servo control and physical contacts only")
                row = _row(model, data, fragment, fragment.vertices, hands, sites)
                row["stage"] = str(label)
                rows.append(row)
                if recorder and index % 2 == 0:
                    recorder.stdin.write(env.render("table", depth=False)["rgb"].tobytes())
        finally:
            if recorder:
                recorder.stdin.close()
                if recorder.wait() != 0:
                    raise RuntimeError("ffmpeg could not write the manipulation video")
        elapsed = perf_counter() - start
        summary = summarize(rows, env.control_dt)
    return {
        "source": str(bundle),
        "trace": str(trace),
        "mujoco_version": mujoco.__version__,
        "fragment_id": fragment_id,
        "seed": seed,
        "simulated_seconds": rows[-1]["time_s"],
        "elapsed_seconds": elapsed,
        "rendered": bool(video),
        "summary": summary,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    report = replay(args.bundle, args.trace, video=args.video)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
