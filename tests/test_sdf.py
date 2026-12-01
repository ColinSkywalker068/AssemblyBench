"""Exercise MuJoCo's own mesh octree and narrow-phase contact dispatch."""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest
import trimesh

from assemblybench.sdf import (
    append_fragment_geoms,
    configure_sdf,
    native_distance,
    quality_report,
    verify_compiled,
)


def model_for(mesh, path, other="", position="0 0 0", second_fragment=False):
    path.write_text(trimesh.exchange.obj.export_obj(mesh, digits=15))
    root = ET.fromstring(f'<mujoco><option gravity="0 0 0"/><asset/><worldbody>{other}</worldbody></mujoco>')
    configure_sdf(root.find("option"))
    if 'mesh="obstacle_mesh"' in other:
        ET.SubElement(root.find("asset"), "mesh", name="obstacle_mesh", file=str(path))
    body = ET.SubElement(root.find("worldbody"), "body", pos=position)
    ET.SubElement(body, "freejoint")
    append_fragment_geoms(root.find("asset"), body, 4, path, (.9, .4, .1, 1))
    ids = [4]
    if second_fragment:
        second = ET.SubElement(root.find("worldbody"), "body", pos="0.03 0 0", mocap="true")
        append_fragment_geoms(root.find("asset"), second, 9, path, (.2, .6, .1, 1))
        ids.append(9)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    verify_compiled(model, ids)
    return model


@pytest.mark.parametrize("other", [
    '<geom name="obstacle" type="box" size=".11 .11 .01" pos="0 0 -.024"/>',
    '<geom type="sphere" size=".01" pos="-1 0 0" contype="0" conaffinity="0"/>'
    '<geom type="sphere" size=".01" pos="-1 0 0" contype="0" conaffinity="0"/>'
    '<geom name="obstacle" type="mesh" mesh="obstacle_mesh" pos=".03 0 0"/>',
])
def test_contact_dispatch(tmp_path, other):
    mesh = trimesh.creation.box(extents=(.04, .038, .035))
    model = model_for(mesh, tmp_path / "original.obj", other=other)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.geom("fragment_sdf_4").id != model.geom("fragment_visual_4").id
    pair = {model.geom("fragment_sdf_4").id, model.geom("obstacle").id}
    assert any({c.geom1, c.geom2} == pair and c.dist < 0 for c in data.contact)


def test_sdf_fragment_contact_with_fixed_anchor(tmp_path):
    mesh = trimesh.creation.box(extents=(.04, .038, .035))
    model = model_for(mesh, tmp_path / "original.obj", second_fragment=True)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pair = {model.geom("fragment_sdf_4").id, model.geom("fragment_sdf_9").id}
    assert any({c.geom1, c.geom2} == pair and c.dist < 0 for c in data.contact)


def test_torus_hole_remains_empty_and_original_frames_are_preserved(tmp_path):
    mesh = trimesh.creation.torus(.045, .009, major_sections=48, minor_sections=24)
    # Off-center and rotated so MuJoCo's internal principal-axis frame differs.
    mesh.apply_transform(trimesh.transformations.rotation_matrix(.47, [1, 0, 0]))
    mesh.apply_translation((.01, .02, -.029))
    model = model_for(mesh, tmp_path / "original.obj")
    points = np.array([[.01, .02, -.029], [.055, .02, -.029], [.18, .02, -.029]])
    distance = native_distance(model, 4, points)
    assert distance[0] > .03
    assert distance[1] < -.007
    assert distance[2] > .10
    report = quality_report(model, 4, mesh.vertices, mesh.faces, samples=48)
    assert report["surface_abs_error_m"]["p95"] < .001
    assert report["near_surface_sign_mismatches"] == 0
    assert report["near_surface_tested"] > 0


def test_compiled_type_guard_detects_convex_substitution(tmp_path):
    model = model_for(trimesh.creation.box(extents=(.04, .038, .035)), tmp_path / "original.obj")
    model.geom_type[model.geom("fragment_sdf_4").id] = mujoco.mjtGeom.mjGEOM_MESH
    with pytest.raises(ValueError, match="SDF"):
        verify_compiled(model, [4])


def test_compiled_guard_detects_mismatched_visual_frame(tmp_path):
    model = model_for(trimesh.creation.box(extents=(.04, .038, .035)), tmp_path / "original.obj")
    model.geom("fragment_visual_4").pos[0] += .001
    with pytest.raises(ValueError, match="displaced visual"):
        verify_compiled(model, [4])


def test_sdf_search_budget_is_tuned_and_validated():
    option = ET.Element("option")
    configure_sdf(option)
    assert option.get("sdf_initpoints") == "80"
    assert option.get("sdf_iterations") == "20"
    with pytest.raises(ValueError, match="positive integer"):
        configure_sdf(option, iterations=0)
