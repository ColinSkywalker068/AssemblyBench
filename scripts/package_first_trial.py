#!/usr/bin/env python3
"""Stage the first AssemblyBench task and its native Codex Harbor job."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import tomllib

from assemblybench.assets import MANIFEST, RAW_TREE, load_bundle, require_released_bundle
from assemblybench.robot_assets import robot_asset_root, verify_robot_assets
from assemblybench.trial.geometry import export_geometry


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "trial" / "harbor"


def copy_bundle(manifest_path, bundle, destination):
    destination.mkdir()
    shutil.copyfile(manifest_path, destination / MANIFEST)
    manifest = json.loads(manifest_path.read_text())
    for row, fragment in zip(manifest["fragments"], bundle.fragments, strict=True):
        relative = Path(row["mesh"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Nonportable bundle mesh path: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fragment.mesh, target)
    return load_bundle(destination)


def copy_robot_assets(source, destination):
    manifests = ROOT / "assemblybench" / "_efe"
    for folder, name in (("hand", "asset-manifest.json"), ("tianji", "tianji-asset-manifest.json")):
        files = list(json.loads((manifests / name).read_text())["files"])
        if folder == "tianji":
            files.append("manifest.json")
        for filename in files:
            target = destination / folder / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / folder / filename, target)
    verify_robot_assets(destination, "sharpa")


def stage_geometry(bundle, destination):
    export_geometry(bundle, destination)
    expected = {
        destination / "graph.json",
        *(destination / "meshes" / f"piece_{part.id}.obj" for part in bundle.fragments),
    }
    entries = list(destination.rglob("*"))
    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in entries):
        raise ValueError("The public geometry must contain only regular files and directories")
    if {path for path in entries if path.is_file()} != expected:
        raise ValueError("The public geometry must contain only graph.json and the three fragment OBJ files")
    if {path for path in entries if path.is_dir()} != {destination / "meshes"}:
        raise ValueError("The public geometry must have only a meshes subdirectory")


def make_job(output, jobs_dir):
    return {
        "jobs_dir": str(jobs_dir),
        "n_attempts": 1,
        "n_concurrent_trials": 1,
        "environment": {"type": "docker"},
        "tasks": [{"path": str(output)}],
        "agents": [{
            "name": "codex",
            "model_name": "openai/gpt-6-astra",
            "env": {"CODEX_AUTH_JSON_PATH": "${CODEX_AUTH_JSON_PATH}"},
            "kwargs": {
                "reasoning_effort": "xhigh",
                "web_search": "disabled",
                "config": tomllib.loads((TEMPLATE / "codex.toml").read_text()),
            },
        }],
    }


def package_trial(bundle_path, output, robot_assets, jobs_dir):
    if output.exists():
        raise FileExistsError(output)
    if any(path == RAW_TREE or RAW_TREE in path.parents for path in (output, jobs_dir)):
        raise ValueError("The task package and job results must be outside the raw dataset tree")
    manifest_path = bundle_path / MANIFEST if bundle_path.is_dir() else bundle_path
    bundle = load_bundle(manifest_path)
    require_released_bundle(bundle)
    if len(bundle.fragments) != 3:
        raise ValueError("This task package requires a three-fragment bundle")
    if bundle.path in output.parents:
        raise ValueError("The task package must be outside the source bundle")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".assemblybench-harbor-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        shutil.copytree(TEMPLATE, stage, ignore=shutil.ignore_patterns("codex.toml"))
        shutil.copyfile(ROOT / "trial" / "instruction.md", stage / "instruction.md")
        environment = stage / "environment"
        sim = environment / "sim"
        copied_bundle = copy_bundle(manifest_path, bundle, sim / "bundle")
        stage_geometry(copied_bundle, environment / "geometry")
        copy_robot_assets(robot_assets, sim / "robot-assets")
        shutil.copytree(ROOT / "assemblybench", sim / "assemblybench",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
        for filename in ("pyproject.toml", "README.md", "constraints.txt"):
            shutil.copyfile(ROOT / filename, sim / filename)
        shutil.copyfile(environment / "rcb_monitor" / "limits.json", stage / "tests" / "rcb_limits.json")
        job = make_job(output, jobs_dir)
        (stage / "job.json").write_text(json.dumps(job, indent=2) + "\n")
        stage.rename(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Three-fragment mug bundle or its AssemblyBench manifest")
    parser.add_argument("output", type=Path, help="New Harbor task directory")
    parser.add_argument("--robot-assets", type=Path, help="Verified Sharpa Wave and Tianji Marvin assets")
    parser.add_argument("--jobs-dir", type=Path, help="Harbor result directory (default: a jobs directory beside OUTPUT)")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    jobs_dir = (args.jobs_dir or output.parent / "jobs").expanduser().resolve()
    package_trial(args.bundle.expanduser().resolve(strict=True), output, robot_asset_root(args.robot_assets), jobs_dir)
    print(output / "job.json")


if __name__ == "__main__":
    main()
