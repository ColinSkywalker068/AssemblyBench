import xml.etree.ElementTree as ET
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from assemblybench.robot import build_robot, robot_asset_root
from assemblybench.robot_assets import verify_robot_assets


@pytest.fixture(scope='module')
def rig():
    assets = robot_asset_root()
    if not (assets / 'tianji' / 'manifest.json').is_file():
        pytest.skip(f'pinned DexHand assets unavailable at {assets}')
    root, spec = build_robot(assets)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), spec


def test_marvin_wave_action_contract_and_effort_limits(rig):
    model, spec = rig
    layout = spec.layout(model)
    assert layout['dim'] == model.nu == 58
    assert layout['arm'] == {'left': slice(0, 7), 'right': slice(7, 14)}
    assert layout['fingers'] == {'left': slice(14, 36), 'right': slice(36, 58)}
    assert model.actuator_ctrllimited.all()
    assert model.actuator_forcelimited.all()
    assert (model.actuator_biasprm[14:, 2] < 0).all()
    np.testing.assert_allclose(model.actuator_forcerange[:14, 1], [108, 108, 66, 66, 18, 18, 18] * 2)
    joints = model.actuator_trnid[:, 0]
    assert model.jnt_actfrclimited[joints].all()
    np.testing.assert_allclose(model.actuator_forcerange, model.jnt_actfrcrange[joints])
    assert model.neq == 0


def test_wrist_cameras_move_with_the_control_sites(rig):
    model, spec = rig
    data = mujoco.MjData(model)
    joint_qpos = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    home = spec.home_targets(model)
    assert home.shape == (58,)
    assert np.all(home >= model.actuator_ctrlrange[:, 0])
    assert np.all(home <= model.actuator_ctrlrange[:, 1])
    data.qpos[joint_qpos] = data.ctrl[:] = home
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    for side, name in spec.wrist_sites.items():
        camera = model.camera(spec.wrist_cameras[side])
        site = model.site(name)
        assert camera.bodyid == site.bodyid
        before = data.cam_xpos[camera.id].copy()
        qpos = joint_qpos[spec.layout(model)['arm'][side].start]
        data.qpos[qpos] += 0.1
        mujoco.mj_forward(model, data)
        assert np.linalg.norm(data.cam_xpos[camera.id] - before) > 1e-3
        data.qpos[qpos] -= 0.1


def test_optional_wuji_uses_same_wrist_interface():
    assets = robot_asset_root()
    if not (assets / 'wuji_v2_2' / 'manifest.json').is_file():
        pytest.skip('optional Wuji 2.2 assets unavailable')
    root, spec = build_robot(assets, hand='wuji')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    layout = spec.layout(model)
    assert spec.id == 'marvin-bimanual-wuji-hand-2.2'
    assert layout['dim'] == 54
    assert layout['fingers'] == {'left': slice(14, 34), 'right': slice(34, 54)}
    assert all(model.site(name).id >= 0 for name in spec.wrist_sites.values())
    assert spec.home_targets(model).shape == (54,)


def test_tianji_colliders_are_checked_against_the_pinned_payload(tmp_path):
    assets = robot_asset_root()
    tianji = assets / "tianji"
    manifest = tianji / "manifest.json"
    if not manifest.is_file():
        pytest.skip("Pinned Tianji assets are unavailable")
    (tmp_path / "hand").symlink_to(assets / "hand", target_is_directory=True)
    target = tmp_path / "tianji"
    target.mkdir()
    (target / "manifest.json").symlink_to(manifest)
    files = json.loads(manifest.read_text())["files"]
    victim = next(name for name in files if Path(name).suffix.lower() in {".stl", ".obj"})
    for name in files:
        linked = target / name
        linked.parent.mkdir(parents=True, exist_ok=True)
        if name == victim:
            data = bytearray((tianji / name).read_bytes())
            data[-1] ^= 1
            linked.write_bytes(data)
        else:
            linked.symlink_to(tianji / name)
    with pytest.raises(ValueError, match="asset modified"):
        verify_robot_assets(tmp_path, "sharpa")
