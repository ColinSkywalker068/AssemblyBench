from dataclasses import replace
import json

import numpy as np
import pytest
import trimesh

from assemblybench.assets import _read_obj, convert
from assemblybench.mating import infer_mates
from assemblybench.trial import geometry


def _box_bundle(tmp_path, centers):
    source = tmp_path / "raw"
    source.mkdir()
    for identifier, center in centers.items():
        mesh = trimesh.creation.box(extents=[.04, .04, .04])
        mesh.apply_translation([*center, .02])
        mesh.export(source / f"piece_{identifier}.obj")
    return convert(source, tmp_path / "bundle", meters_per_unit=1., anchor_id=2)


@pytest.fixture
def square_bundle(tmp_path):
    bundle = _box_bundle(tmp_path, {2: (0., 0.), 7: (.04, 0.), 11: (.04, .04), 29: (0., .04)})
    west, east, northeast, northwest = bundle.fragments
    rotated_frame = east.T_A_F.copy()
    rotated_frame[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    east = replace(east, vertices=east.vertices @ rotated_frame[:3, :3], T_A_F=rotated_frame)
    return replace(bundle, fragments=(northwest, east, west, northeast))


def test_geometry_export_preserves_metric_meshes_and_only_genuine_relative_mates(tmp_path, square_bundle):
    output = tmp_path / "public"
    audit = geometry.export_geometry(square_bundle, output)
    assert audit == {
        "fragment_count": 4, "edge_count": 4, "connected": True,
        "cycle_consistent": True, "reconstructs_ground_truth": True,
    }
    graph = json.loads((output / "graph.json").read_text())
    assert set(graph) == {"version", "units", "transform_convention", "fragments", "edges"}
    assert graph["version"] == 1
    assert graph["units"] == "m"
    assert graph["fragments"] == [
        {"id": identifier, "mesh": f"meshes/piece_{identifier}.obj"} for identifier in (2, 7, 11, 29)
    ]

    fragments = {fragment.id: fragment for fragment in square_bundle.fragments}
    assert {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()} == {
        "graph.json", *(row["mesh"] for row in graph["fragments"]),
    }
    for row in graph["fragments"]:
        fragment = fragments[row["id"]]
        mesh_path = output / row["mesh"]
        vertices, faces = _read_obj(mesh_path.read_bytes(), mesh_path)
        np.testing.assert_array_equal(vertices, fragment.vertices)
        np.testing.assert_array_equal(faces, fragment.faces)

    edges = {}
    for row in graph["edges"]:
        assert set(row) == {"left", "right", "T_left_from_right"}
        edges[row["left"], row["right"]] = np.asarray(row["T_left_from_right"])
    assert set(edges) == {(2, 7), (2, 29), (7, 11), (11, 29)}
    np.testing.assert_allclose(edges[2, 7], [[0, -1, 0, .04], [1, 0, 0, 0],
                                             [0, 0, 1, 0], [0, 0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(edges[2, 7] @ edges[7, 11] @ edges[11, 29], edges[2, 29], atol=1e-12)


def test_geometry_export_rejects_disconnected_mate_graph(tmp_path):
    bundle = _box_bundle(tmp_path, {2: (0., 0.), 7: (.04, 0.), 11: (.08, .04)})
    output = tmp_path / "public"
    with pytest.raises(ValueError, match="disconnected"):
        geometry.export_geometry(bundle.path, output)
    assert not output.exists()


def test_geometry_export_rejects_a_cycle_with_inconsistent_relative_transforms(tmp_path, square_bundle, monkeypatch):
    genuine_pairs = infer_mates(square_bundle)
    perturbed = genuine_pairs[-1].relative.copy()
    perturbed[0, 3] += 1e-7
    pairs = (*genuine_pairs[:-1], replace(genuine_pairs[-1], relative=perturbed))
    monkeypatch.setattr(geometry, "infer_mates", lambda *_: pairs)
    output = tmp_path / "public"
    with pytest.raises(ValueError, match="cycle"):
        geometry.export_geometry(square_bundle, output)
    assert not output.exists()
