"""Compose the pinned EFE embodiment, tabletop, and native SDF fragments."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .control import quaternion_wxyz
from .assets import TABLE_Z
from .attachment import append_welds
from .robot import build_robot
from .sdf import append_fragment_geoms, configure_sdf, verify_compiled

TABLE_XY = (.635, 0.)
TABLE_HALF_XY = (.44, .50)
VISUAL_ASSETS = Path(__file__).resolve().with_name("visual_assets")
PALETTE = (
    (.25, .50, .66, 1), (.79, .66, .46, 1), (.88, .56, .24, 1),
    (.24, .62, .49, 1), (.66, .44, .53, 1), (.47, .53, .76, 1),
)


def numbers(values):
    return " ".join(format(float(value), ".17g") for value in values)


def section(root, tag):
    child = root.find(tag)
    return child if child is not None else ET.SubElement(root, tag)


def look_at(position, target):
    back = np.asarray(position) - target
    back /= np.linalg.norm(back)
    right = np.cross((0., 0., 1.), back)
    right /= np.linalg.norm(right)
    return numbers(np.r_[right, np.cross(back, right)])


def fragment_name(fragment_id):
    return f"fragment_{fragment_id}"


def fragment_body(world, asset, fragment, pose, is_anchor, color):
    body = ET.SubElement(
        world, "body", name=fragment_name(fragment.id),
        pos=numbers(pose[:3, 3]), quat=numbers(quaternion_wxyz(pose[:3, :3])),
    )
    if is_anchor:
        # Set once on reset. The fixture is fixed for the entire rollout.
        body.set("mocap", "true")
    else:
        ET.SubElement(body, "freejoint", name=f"{fragment_name(fragment.id)}_free")
    inertia = np.asarray(fragment.inertia)
    matrix_axes = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    ET.SubElement(
        body, "inertial", pos="0 0 0", mass=str(fragment.mass),
        fullinertia=numbers([inertia[row, column] for row, column in matrix_axes]),
    )
    append_fragment_geoms(asset, body, fragment.id, fragment.mesh, color)


def workshop_materials(asset):
    textures = (
        ("stone_worktop", "1 1", "false"),
        ("concrete_floor", ".55 .55", "true"),
        ("painted_plaster", ".5 .5", "true"),
    )
    for name, repeat, uniform in textures:
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(VISUAL_ASSETS / f"{name}.png"))
        ET.SubElement(asset, "material", name=name, texture=name, texrepeat=repeat,
                      texuniform=uniform, specular=".09", shininess=".13")


def workshop_backdrop(world):
    # Append the room surfaces after all physics bodies to keep collider IDs stable.
    decor = ET.SubElement(world, "body", name="workshop_decor")
    # MuJoCo maps 2D textures to a box's local Z faces.
    cos_45 = np.sqrt(.5)
    walls = (
        ("back", (-.70, -.12, 1.44), (1.44, 1.85, .05), (cos_45, 0., cos_45, 0.)),
        ("side", (.76, 1.18, 1.44), (1.46, 1.44, .05), (cos_45, cos_45, 0., 0.)),
    )
    for name, position, size, rotation in walls:
        ET.SubElement(decor, "geom", name=f"workshop_{name}_wall", type="box",
                      pos=numbers(position), size=numbers(size), quat=numbers(rotation), material="painted_plaster",
                      contype="0", conaffinity="0", mass="0")
    for name, position, size in (
        ("back", (-.643, -.12, .037), (.009, 1.85, .037)),
        ("side", (.76, 1.123, .037), (1.46, .009, .037)),
    ):
        ET.SubElement(decor, "geom", name=f"workshop_{name}_baseboard", type="box",
                      pos=numbers(position), size=numbers(size), rgba=".64 .65 .63 1",
                      contype="0", conaffinity="0", mass="0")


def workcell(root):
    world = section(root, "worldbody")
    visual = section(root, "visual")
    section(visual, "global").attrib.update(offwidth="1280", offheight="960")
    section(visual, "map").attrib.update(znear=".003", zfar="8")
    # EFE pot_shelf_transfer lighting and grinder_crank shadow/AA settings.
    section(visual, "quality").attrib.update(shadowsize="4096", offsamples="4")
    section(visual, "headlight").attrib.update(ambient=".30 .30 .30", diffuse=".45 .45 .45",
                                            specular=".10 .10 .10")
    asset = section(root, "asset")
    workshop_materials(asset)
    ET.SubElement(asset, "texture", name="bench_sky", type="skybox", builtin="gradient",
                  rgb1=".79 .81 .81", rgb2=".57 .62 .64", width="128", height="128")
    ET.SubElement(world, "light", name="bench_key", pos=".10 -1 2.5",
                  dir=".30 .30 -1", diffuse=".75 .75 .72", castshadow="true")
    ET.SubElement(world, "light", name="bench_fill", pos="1.5 1.4 2",
                  dir="-.40 -.40 -1", diffuse=".45 .48 .50", castshadow="false")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .05", material="concrete_floor",
                  friction=".85 .005 .0001")
    ET.SubElement(
        world, "geom", name="tabletop", type="box", pos=numbers((*TABLE_XY, TABLE_Z - .025)),
        size=numbers((*TABLE_HALF_XY, .025)), material="stone_worktop", friction=".85 .008 .0002",
        condim="4", solref=".008 1", priority="1",
    )
    for x in (.33, .94):
        for y in (-.34, .34):
            ET.SubElement(
                world, "geom", name=f"leg_{x}_{y}", type="box", pos=numbers((x, y, .385)),
                size=".028 .028 .385", rgba=".21 .24 .28 1", friction=".8 .005 .0001",
            )
    for name, position, target, fovy in (
        ("overview", (1.6, -1.30, 1.86), (.46, 0., 1.02), 47),
        ("table", (1.25, -.82, 1.63), (.62, 0., .84), 43),
    ):
        ET.SubElement(world, "camera", name=name, pos=numbers(position),
                      xyaxes=look_at(position, target), fovy=str(fovy))
    return world, asset


def build_scene(
    bundle, initial, *, robot_assets=None, hand="sharpa", sdf_initpoints=None, sdf_iterations=None,
    mates=(), attachment_config=None, fixed_anchor=True,
):
    root, rig = build_robot(robot_assets, hand)
    root.set("model", "AssemblyBench Fragment Assembly")
    option = section(root, "option")
    option.attrib.update(timestep=".002", integrator="implicitfast", cone="elliptic",
                         gravity="0 0 -9.81", iterations="80", impratio="10")
    search = {key: value for key, value in (("initpoints", sdf_initpoints), ("iterations", sdf_iterations))
              if value is not None}
    configure_sdf(option, **search)
    world, asset = workcell(root)
    for index, (fragment, pose) in enumerate(zip(bundle.fragments, initial, strict=True)):
        fragment_body(
            world, asset, fragment, pose, fixed_anchor and fragment.id == bundle.anchor_id,
            PALETTE[index % len(PALETTE)],
        )
    workshop_backdrop(world)
    append_welds(root, mates, config=attachment_config)
    xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    verify_compiled(model, [fragment.id for fragment in bundle.fragments])
    if not np.all(model.actuator_forcelimited) or not np.all(model.actuator_ctrllimited):
        raise RuntimeError("Every robot actuator must have compiled control and force limits")
    return model, rig, xml


def with_reset_keyframe(xml, data):
    """Embed a reset snapshot for inspection with MuJoCo's native viewer."""
    root = ET.fromstring(xml)
    key = ET.SubElement(
        section(root, "keyframe"), "key", name="episode_start",
        time=str(data.time), qpos=numbers(data.qpos), qvel=numbers(data.qvel), ctrl=numbers(data.ctrl),
    )
    if data.mocap_pos.size:
        key.attrib.update(mpos=numbers(data.mocap_pos.ravel()), mquat=numbers(data.mocap_quat.ravel()))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
