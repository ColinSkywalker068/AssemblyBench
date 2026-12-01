"""Install the pinned DexHandExam robot assets into a user-owned directory."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import shutil

from ._efe.prepare_assets import fetch_all, prepare_tianji

_UPSTREAM = Path(__file__).with_name("_efe")
_DEFAULT_ASSETS = Path("/local_data/yz11445/tools/assemblybench/efe-assets")


def robot_asset_root(asset_dir=None):
    """Locate the directory containing hand/, tianji/, and optionally wuji_v2_2/."""
    return Path(asset_dir or os.environ.get("ASSEMBLYBENCH_ROBOT_ASSETS") or _DEFAULT_ASSETS).expanduser().resolve()


def _manifest(name):
    return json.loads((_UPSTREAM / name).read_text())


def verify_robot_assets(path, hand):
    """Verify pinned model data before parsing the template's MJCF and meshes."""
    sharpa = _manifest("asset-manifest.json")
    collections = [(path / "hand", sharpa["files"])]
    manifest_dirs = [("tianji-asset-manifest.json", path / "tianji")]
    if hand == "wuji":
        manifest_dirs.append(("wuji-asset-manifest.json", path / "wuji_v2_2"))
    for name, folder in manifest_dirs:
        installed = folder / "manifest.json"
        expected = (_UPSTREAM / name).read_bytes()
        if not installed.is_file() or installed.read_bytes() != expected:
            raise ValueError(f"Missing or mismatched manifest at {installed}. See assemblybench.robot_assets.")
        collections.append((folder, json.loads(expected)["files"]))
    for folder, entries in collections:
        for filename, expected in entries.items():
            file = folder / filename
            if not file.is_file() or file.stat().st_size != expected["bytes"]:
                raise ValueError(f"Pinned robot asset missing or invalid: {file}. See assemblybench.robot_assets.")
            if hashlib.sha256(file.read_bytes()).hexdigest() != expected["sha256"]:
                raise ValueError(f"Pinned robot asset modified: {file}")


def install_robot_assets(destination, *, wuji=False, build_dir=None):
    """Fetch byte-verified assets, rebuilding the Marvin meshes with EFE's converter."""
    destination = robot_asset_root(destination)
    sharpa = _manifest("asset-manifest.json")
    fetch_all(sharpa,
              f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{sharpa['source_commit']}/sharpa_wave/",
              destination / "hand", lambda path: path)
    if wuji:
        manifest_name = "wuji-asset-manifest.json"
        spec = _manifest(manifest_name)
        folder = destination / "wuji_v2_2"
        fetch_all(spec,
                  f"https://raw.githubusercontent.com/wuji-technology/wuji-description/{spec['source_commit']}/",
                  folder, lambda path: path if path in ("LICENSE", "CHANGELOG.md") else f"hand2/hand2_2/body/{path}")
        shutil.copyfile(_UPSTREAM / manifest_name, folder / "manifest.json")
    build_dir = Path(build_dir).resolve() if build_dir is not None else destination / "tianji-build"
    prepare_tianji(destination / "tianji", build_dir)
    print(f"Pinned robot assets available in {destination}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=robot_asset_root())
    parser.add_argument("--wuji", action="store_true", help="Also fetch the optional Wuji Hand 2.2 meshes.")
    parser.add_argument("--build-dir", type=Path, help="Cache for the original Marvin archive and conversion inputs.")
    args = parser.parse_args()
    install_robot_assets(args.destination, wuji=args.wuji, build_dir=args.build_dir)


if __name__ == "__main__":
    main()
