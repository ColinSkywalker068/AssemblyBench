"""Export fragment geometry and relative mate transforms for the agent."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from assemblybench.assets import Bundle, _validate_arrays, _validate_ids, _validate_transform, _write_obj, load_bundle
from assemblybench.mating import MatingConfig, infer_mates


_TRANSFORM_ATOL = 1e-8


def _mate_edges(bundle, fragments):
    config = MatingConfig()
    # Projection onto a slightly tilted mate plane can increase the residual
    # beyond the distance measured along the left patch's normal.
    patch_tolerance_m = 2 * config.plane_tolerance_m
    adjacency = {fragment.id: [] for fragment in fragments}
    edges = []
    seen = set()
    for pair in infer_mates(bundle, config):
        left, right = pair.ids
        if left >= right or left not in adjacency or right not in adjacency or pair.ids in seen:
            raise ValueError(f"Invalid mate edge {pair.ids}")
        seen.add(pair.ids)
        relative = _validate_transform(pair.relative, f"mate edge {pair.ids}")
        measurement = pair.measure(
            np.eye(4), relative, gap_m=patch_tolerance_m,
            max_penetration_m=patch_tolerance_m, min_coverage=1.,
        )
        if not measurement.eligible:
            raise ValueError(f"Inconsistent interface geometry for mate edge {pair.ids}")
        adjacency[left].append((right, relative))
        adjacency[right].append((left, np.linalg.inv(relative)))
        edges.append({"left": left, "right": right, "T_left_from_right": relative.tolist()})

    root = fragments[0]
    root_from_fragment = {root.id: np.eye(4)}
    frontier = [root.id]
    while frontier:
        left = frontier.pop()
        for right, left_from_right in adjacency[left]:
            root_from_right = root_from_fragment[left] @ left_from_right
            if right in root_from_fragment:
                if not np.allclose(root_from_fragment[right], root_from_right, rtol=0, atol=_TRANSFORM_ATOL):
                    raise ValueError(f"Inconsistent mate cycle at fragment {right}")
            else:
                root_from_fragment[right] = root_from_right
                frontier.append(right)
    if len(root_from_fragment) != len(fragments):
        raise ValueError("The mate graph is disconnected")

    root_from_assembly = np.linalg.inv(root.T_A_F)
    for fragment in fragments:
        expected = root_from_assembly @ fragment.T_A_F
        if not np.allclose(root_from_fragment[fragment.id], expected, rtol=0, atol=_TRANSFORM_ATOL):
            raise ValueError(f"The mate graph does not reconstruct fragment {fragment.id}")
    return edges


def export_geometry(bundle: Bundle | str | Path, output: Path) -> dict[str, int | bool]:
    """Publish ``graph.json`` and exact metric, mesh-local OBJ surfaces.

    ``output`` must be a new directory. Bind-mount the published directory
    read-only when exposing it to the agent. The returned audit contains only
    counts and results of checks on the published geometry.
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    fragments = sorted(bundle.fragments, key=lambda fragment: fragment.id)
    _validate_ids([fragment.id for fragment in fragments])
    for fragment in fragments:
        _validate_arrays(fragment.vertices, fragment.faces, f"fragment {fragment.id}")
        _validate_transform(fragment.T_A_F, f"fragment {fragment.id}")
    edges = _mate_edges(bundle, fragments)

    graph = {
        "version": 1,
        "units": "m",
        "transform_convention": (
            "T_left_from_right maps homogeneous column coordinates from the right mesh-local frame "
            "to the left mesh-local frame. Compose as T_world_from_right = "
            "T_world_from_left @ T_left_from_right."
        ),
        "fragments": [{"id": fragment.id, "mesh": f"meshes/piece_{fragment.id}.obj"} for fragment in fragments],
        "edges": edges,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".geometry-", dir=output.parent) as staging:
        staging = Path(staging)
        public = staging / "geometry"
        (public / "meshes").mkdir(parents=True)
        for fragment, row in zip(fragments, graph["fragments"], strict=True):
            _write_obj(public / row["mesh"], fragment.vertices, fragment.faces)
        (public / "graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        public.rename(output)

    return {
        "fragment_count": len(fragments),
        "edge_count": len(edges),
        "connected": True,
        "cycle_consistent": True,
        "reconstructs_ground_truth": True,
    }
