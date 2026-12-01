"""Asset conversion, headless execution, trajectory scoring, and viewing."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image

from . import astra
from .assets import DEFAULT_MIN_VOLUME_FRACTION, convert_released
from .attachment import AttachmentConfig
from .control import WristTarget
from .environment import Environment, EnvironmentConfig
from .evaluation import AssemblyCriteria
from .scene import with_reset_keyframe
from .sdf import quality_report


def _output_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _capture(env, output, suffix):
    for name in env.cameras.names:
        frame = env.render(name)
        Image.fromarray(frame["rgb"]).save(output / f"{name}_{suffix}.png")
        np.save(output / f"{name}_{suffix}_depth_m.npy", frame["depth_m"])
        _output_json(output / f"{name}_{suffix}_camera.json", {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in frame.items() if key not in ("rgb", "depth_m")
        })


def _execute(args, env):
    actions = None
    if args.actions is not None:
        actions = np.load(args.actions, allow_pickle=False) if args.actions.suffix.lower() == ".npy" else json.loads(
            args.actions.read_text()
        )
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2 or actions.shape[1] != env.model.nu or not len(actions) or not np.isfinite(actions).all():
            raise ValueError(f"Trajectories must have shape (positive number of steps, {env.model.nu}) and be finite")
        if len(actions) > args.steps:
            raise ValueError("Trajectory exceeds the episode horizon")
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    observation, initial = env.reset()
    output.mkdir(parents=True, exist_ok=False)
    (output / "scene.xml").write_text(with_reset_keyframe(env.xml, env.data) + "\n")
    if args.capture:
        _capture(env, output, "initial")
    home = env.data.ctrl.copy()
    action_rows = []
    if actions is None:
        # A brief proprioceptive exercise. It does not prescribe any object motion.
        wrists = observation["wrist_pose"]
        targets = {side: WristTarget(pose[:3] + [.02, 0, 0], pose[3:]) for side, pose in wrists.items()}
        shifted, diagnostics = env.cartesian_action(wrists=targets)
        if not all(row.converged for row in diagnostics.values()):
            raise RuntimeError(f"Smoke wrist targets failed: {diagnostics}")
        fingers = slice(14, env.model.nu)
        shifted[fingers] = np.clip(
            home[fingers] + .08 * np.diff(env.action_bounds[fingers], axis=1).ravel(),
            env.action_bounds[fingers, 0], env.action_bounds[fingers, 1],
        )
        actions = [
            home + np.sin(np.pi * (step + 1) / (args.steps + 1)) * (shifted - home)
            for step in range(args.steps)
        ]
    starting_joints = observation["joint_position"].copy()
    max_joint_delta = 0.
    for action in actions:
        observation, reward, terminated, truncated, final = env.step(action)
        action_rows.append(env.data.ctrl.copy())
        delta = np.abs(observation["joint_position"] - starting_joints)
        max_joint_delta = max(max_joint_delta, float(np.max(delta)))
        if terminated or truncated:
            break
    np.save(output / "applied_actions.npy", action_rows)
    report = {
        "mujoco_version": mujoco.__version__,
        "robot": env.rig.id,
        "actuators": env.model.nu,
        "action_names": env.action_names,
        "control_dt_s": env.control_dt,
        "seed": args.seed,
        "layout": args.arrangement,
        "bundle": str(args.bundle.resolve()),
        "bundle_sha256": env.bundle.bundle_hash,
        "configuration": vars(env.config),
        "criteria": vars(env.criteria),
        "attachment_config": vars(env.attachment_config),
        "attachment_events": env.attachment_events(),
        "initial": initial,
        "final": final,
        "cycle": {"reward": reward, "terminated": terminated, "truncated": truncated},
        "simulated_s": observation["time_s"],
        "wall_s": time.perf_counter() - start,
        "max_joint_delta_rad": max_joint_delta,
        "sdf_initpoints": int(env.model.opt.sdf_initpoints),
        "sdf_iterations": int(env.model.opt.sdf_iterations),
    }
    if args.quality_samples:
        report["sdf_quality"] = {
            fragment.id: quality_report(
                env.model, fragment.id, fragment.vertices, fragment.faces, samples=args.quality_samples, seed=args.seed
            )
            for fragment in env.bundle.fragments
        }
    _output_json(output / "run.json", report)
    if args.capture:
        _capture(env, output, "final")
    print(json.dumps({key: report[key] for key in (
        "mujoco_version", "robot", "actuators", "layout", "simulated_s", "max_joint_delta_rad", "cycle"
    )}, indent=2))


def _view(env, debug_contacts=False):
    from mujoco import viewer

    env.reset()
    with viewer.launch_passive(env.model, env.data) as handle:
        with handle.lock():
            handle.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            handle.cam.fixedcamid = env.model.camera("overview").id
            handle.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = debug_contacts
            handle.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = debug_contacts
        while handle.is_running():
            started = time.monotonic()
            with handle.lock():
                _, _, terminated, truncated, _ = env.step(env.data.ctrl.copy())
                if terminated or truncated:
                    env.reset()
            handle.sync()
            time.sleep(max(0, env.control_dt - (time.monotonic() - started)))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="assemblybench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    astra.add_arguments(commands.add_parser("astra", help="run the Astra subscription agent"))
    import_cmd = commands.add_parser("convert", help="Import a fracture from a released Breaking Bad compressed archive")
    import_cmd.add_argument("source", type=Path)
    import_cmd.add_argument("output", type=Path)
    import_cmd.add_argument("--prefix", required=True, help="Fracture directory inside the released compressed ZIP")
    import_cmd.add_argument("--meters-per-unit", type=float)
    import_cmd.add_argument("--max-extent-m", type=float, default=.18)
    import_cmd.add_argument("--density", type=float, default=1000.)
    import_cmd.add_argument("--anchor-id", type=int)
    import_cmd.add_argument(
        "--min-volume-fraction", type=float, default=DEFAULT_MIN_VOLUME_FRACTION,
        help="Omit pieces below this share of intact volume (default 0.025, use 0 to keep all)",
    )
    for command in ("run", "view"):
        sub = commands.add_parser(command, help={"run": "Run headlessly and save a receipt", "view": "Launch MuJoCo viewer"}[command])
        sub.add_argument("bundle", type=Path)
        sub.add_argument("--robot-assets", type=Path)
        sub.add_argument("--hand", default="sharpa")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--no-attachment", action="store_true", help="Disable welds for contact-only validation")
        sub.add_argument("--attachment-config", type=Path, help="Private JSON overrides for attachment thresholds")
        sub.add_argument("--arrangement", choices=("scattered", "organized"), default="scattered")
        sub.add_argument("--steps", type=int, default=100 if command == "run" else 1500)
        sub.add_argument("--warmup-s", type=float, default=1.)
        sub.add_argument("--sdf-initpoints", type=int)
        sub.add_argument("--sdf-iterations", type=int)
        if command == "run":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--actions", type=Path, help="Replay a JSON or NPY action array")
            sub.add_argument("--capture", action="store_true", help="Save synchronized RGB, depth and calibration")
            sub.add_argument("--quality-samples", type=int, default=0)
            sub.add_argument("--require-release", action="store_true")
        else:
            sub.add_argument("--debug-contacts", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "astra":
        astra.execute(args, parser)
        return
    if args.command == "run" and args.quality_samples < 0:
        parser.error("--quality-samples must be nonnegative")

    if args.command == "convert":
        bundle = convert_released(
            args.source, args.output, prefix=args.prefix, meters_per_unit=args.meters_per_unit,
            max_extent_m=args.max_extent_m, density=args.density, anchor_id=args.anchor_id,
            min_volume_fraction=args.min_volume_fraction,
        )
        filtered = bundle.provenance["volume_filter"]
        print(f"Imported {filtered['count']} of {filtered['raw_count']} fragments "
              f"(reference {bundle.anchor_id}) at {bundle.path}")
        if filtered["omitted_fragment_ids"]:
            print(f"Omitted fragment IDs: {filtered['omitted_fragment_ids']}")
        return
    config = EnvironmentConfig(
        seed=args.seed, arrangement=args.arrangement, hand=args.hand,
        warmup_s=args.warmup_s, max_steps=args.steps, privileged=args.command == "run",
        sdf_initpoints=args.sdf_initpoints, sdf_iterations=args.sdf_iterations,
        attachment_enabled=not args.no_attachment,
    )
    criteria = AssemblyCriteria(require_release=getattr(args, "require_release", False))
    attachment = AttachmentConfig(**json.loads(args.attachment_config.read_text())) if args.attachment_config else None
    with Environment(
        args.bundle, config=config, robot_assets=args.robot_assets, criteria=criteria, attachment_config=attachment,
    ) as env:
        if args.command == "run":
            _execute(args, env)
        else:
            _view(env, args.debug_contacts)


if __name__ == "__main__":
    main()
