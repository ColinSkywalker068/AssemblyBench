import hashlib
import json
import zipfile

import numpy as np
import pytest
import trimesh

from assemblybench.assets import TABLE_Z, convert, layout, load_bundle


def make_source(path):
    path.mkdir()
    for index, x in ((4, -.055), (8, .055), (12, 0.0)):
        mesh = trimesh.creation.box((.08, .05, .05))
        mesh.apply_translation((x, .065 if index == 12 else 0, 0))
        mesh.export(path / f'piece_{index}.obj')
    return path


def test_raw_bundle_preserves_numeric_ids_and_shared_frame(tmp_path):
    source = make_source(tmp_path / 'source')
    bundle = convert(source, tmp_path / 'bundle', meters_per_unit=2, anchor_id=8)
    assert bundle.anchor_id == 8
    assert [fragment.id for fragment in bundle.fragments] == [4, 8, 12]
    for fragment in bundle.fragments:
        original = trimesh.load(source / f'piece_{fragment.id}.obj', process=False)
        restored = trimesh.transform_points(fragment.vertices, fragment.T_A_F)
        np.testing.assert_allclose(np.unique(restored, axis=0), np.unique(2 * original.vertices, axis=0))
        assert fragment.mass == pytest.approx(1000 * original.volume * 8)
        assert fragment.quality['components'] == 1
        assert fragment.quality['watertight']
        exported = trimesh.load(fragment.mesh, process=False)
        np.testing.assert_array_equal(exported.vertices, fragment.vertices)
        np.testing.assert_array_equal(exported.faces, fragment.faces)


def test_seeded_layout_preserves_target_rigidity_and_fixture(tmp_path):
    bundle = convert(make_source(tmp_path / 'source'), tmp_path / 'bundle')
    for arrangement in ('scattered', 'organized'):
        initial, goals = layout(bundle, 12, arrangement=arrangement)
        reset, _ = layout(bundle, 12, arrangement=arrangement)
        assert not np.allclose(initial, layout(bundle, 13, arrangement=arrangement)[0])
        np.testing.assert_array_equal(initial, reset)
        world = goals[0] @ np.linalg.inv(bundle.fragments[0].T_A_F)
        for pose, goal, fragment in zip(initial, goals, bundle.fragments, strict=True):
            np.testing.assert_allclose(world @ fragment.T_A_F, goal)
            assert trimesh.transform_points(fragment.vertices, pose)[:, 2].min() >= TABLE_Z - 1e-8
            if fragment.id == bundle.anchor_id:
                np.testing.assert_array_equal(pose, goal)


def test_invalid_mesh_is_rejected_without_publishing(tmp_path):
    source = make_source(tmp_path / 'source')
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces)) != 0)
    mesh.export(source / 'piece_4.obj')
    requested = tmp_path / 'bundle'
    with pytest.raises(ValueError, match='piece_4.*watertight'):
        convert(source, requested)
    assert not requested.exists()


def test_zip_selects_exact_pattern_and_checks_content_hash(tmp_path):
    source = make_source(tmp_path / 'source')
    archive = tmp_path / 'source.zip'
    prefix = 'everyday/Mug/chosen/fractured_0'
    with zipfile.ZipFile(archive, 'w') as handle:
        for path in source.iterdir():
            handle.write(path, f'{prefix}/{path.name}')
            handle.write(path, f'{prefix}_other/{path.name}')
    bundle = convert(archive, tmp_path / 'bundle', prefix=prefix)
    assert len(bundle.fragments) == 3
    bundle.fragments[0].mesh.write_text('changed')
    with pytest.raises(ValueError, match='integrity'):
        load_bundle(tmp_path / 'bundle')


def test_legacy_scene_preserves_mass_frames_and_relative_layout(tmp_path):
    source = tmp_path / 'isaac'
    source.mkdir()
    rows, artifacts = [], {}
    mesh = trimesh.creation.box((.04, .04, .04))
    for index, offset in ((4, -.02), (8, .02)):
        transform = np.eye(4)
        transform[0, 3] = offset
        name = f'piece_{index}.npz'
        np.savez(source / name, vertices=mesh.vertices, faces=mesh.faces)
        artifacts[name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
        rows.append({'id': index, 'mesh': name, 'T_A_F': transform.tolist(),
                     'mass_kg': .1, 'inertia_kg_m2': (mesh.moment_inertia * .1 / mesh.volume).tolist()})
    manifest = {'units': 'm', 'material': {'density': .1 / mesh.volume}, 'fragments': rows, 'artifacts': artifacts}
    manifest['bundle_hash'] = hashlib.sha256(json.dumps(
        manifest, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
    (source / 'asset_manifest.json').write_text(json.dumps(manifest))
    world = np.eye(4)
    world[2, 3] = .77
    goals = np.stack([world @ row['T_A_F'] for row in rows])
    initial = goals.copy()
    initial[0, 0, 3] -= .15
    scene = {'asset_path': str(source), 'asset_bundle_hash': manifest['bundle_hash'],
             'scene_config': {'table_z': .75}, 'anchor': {'fragment_id': 8, 'index': 1},
             'assembly_frame': world.tolist(), 'private_goal_poses': goals.tolist(),
             'realized_poses': initial.tolist()}
    scene_path = tmp_path / 'scene_manifest.json'
    scene_path.write_text(json.dumps(scene))
    bundle = convert(scene_path, tmp_path / 'bundle')
    assert bundle.anchor_id == 8
    assert bundle.fragments[0].mass == .1
    np.testing.assert_array_equal(bundle.fragments[0].T_A_F, rows[0]['T_A_F'])
    replayed, new_goals = layout(bundle, 0, replay=True)
    np.testing.assert_allclose(replayed[:, :3, 3] - new_goals[:, :3, 3],
                               initial[:, :3, 3] - goals[:, :3, 3], atol=1e-12)
    np.testing.assert_allclose(replayed[:, :3, :3], initial[:, :3, :3])
    assert replayed[0, 2, 3] == pytest.approx(initial[0, 2, 3] + TABLE_Z - .75)


def make_released_archive(archive, meshes):
    from io import BytesIO
    from scipy import sparse

    mesh = trimesh.util.concatenate(meshes)
    model = 'everyday_compressed/Mug/example'
    prefix = model + '/fractured_4'
    mapping = BytesIO()
    sparse.save_npz(mapping, sparse.eye(len(mesh.vertices), format='csr'))
    labels = BytesIO()
    np.save(labels, np.repeat(np.arange(len(meshes)), [len(piece.vertices) for piece in meshes]))
    with zipfile.ZipFile(archive, 'w') as handle:
        handle.writestr(model + '/compressed_mesh.obj', trimesh.exchange.obj.export_obj(mesh))
        handle.writestr(model + '/compressed_data.npz', mapping.getvalue())
        handle.writestr(prefix + '/compressed_fracture.npy', labels.getvalue())
    return prefix


def test_released_compressed_archive_keeps_labels_and_source_axes(tmp_path):
    from assemblybench.assets import convert_released, require_released_bundle
    from assemblybench.environment import Environment, EnvironmentConfig

    source = make_source(tmp_path / 'source')
    meshes = [trimesh.load(source / f'piece_{index}.obj') for index in (4, 8, 12)]
    archive = tmp_path / 'official.zip'
    prefix = make_released_archive(archive, meshes)
    bundle = convert_released(archive, tmp_path / 'bundle', prefix=prefix, meters_per_unit=1)
    require_released_bundle(bundle)
    for config in (EnvironmentConfig(fixed_anchor=True), EnvironmentConfig(replay=True)):
        with pytest.raises(ValueError, match="free fragments"):
            Environment(bundle, config=config)
    assert [part.id for part in bundle.fragments] == [0, 1, 2]
    for part, mesh in zip(bundle.fragments, meshes, strict=True):
        np.testing.assert_allclose(part.T_A_F[:3, 3], mesh.center_mass, atol=1e-8)


def test_released_volume_filter_preserves_cutoff_ids_and_scale(tmp_path):
    from assemblybench.assets import convert_released, require_released_bundle

    meshes = []
    x = 0
    for width in (36, 1, 40, 2, 1):
        mesh = trimesh.creation.box((width, 1, 1))
        mesh.apply_translation((x + width / 2, 0, 0))
        x += width
        meshes.append(mesh)
    archive = tmp_path / 'official.zip'
    prefix = make_released_archive(archive, meshes)

    filtered = convert_released(archive, tmp_path / 'filtered', prefix=prefix)
    complete = convert_released(archive, tmp_path / 'complete', prefix=prefix, min_volume_fraction=0)
    require_released_bundle(filtered)
    assert [part.id for part in complete.fragments] == [0, 1, 2, 3, 4]
    assert [part.id for part in filtered.fragments] == [0, 2, 3]
    assert not (filtered.path / 'piece_1.obj').exists()
    receipt = filtered.provenance["volume_filter"]
    assert receipt['raw_count'] == 5 and receipt['count'] == 3
    assert receipt['fragment_ids'] == [0, 2, 3]
    assert receipt['volume_fractions'] == pytest.approx([36 / 80, 40 / 80, 1 / 40])
    assert receipt['omitted_fragment_ids'] == [1, 4]
    assert receipt['omitted_volume_fractions'] == pytest.approx([1 / 80, 1 / 80])
    assert filtered.provenance['meters_per_unit'] == complete.provenance['meters_per_unit']
    for part in filtered.fragments:
        original = complete.fragments[part.id]
        np.testing.assert_array_equal(part.T_A_F, original.T_A_F)
        np.testing.assert_array_equal(part.vertices, original.vertices)

    with pytest.raises(ValueError, match="fewer than two"):
        convert_released(archive, tmp_path / 'insufficient', prefix=prefix, min_volume_fraction=.49)
    assert not (tmp_path / 'insufficient').exists()

    prior = convert(archive, tmp_path / 'prior', prefix=prefix)
    with pytest.raises(ValueError, match="reimport"):
        require_released_bundle(prior)


def test_benchmark_import_rejects_unverified_obj_directory(tmp_path):
    from assemblybench.assets import convert_released

    source = make_source(tmp_path / "source")
    with pytest.raises(ValueError, match="released Breaking Bad"):
        convert_released(source, tmp_path / "bundle", prefix="Mug/example/fractured_4")
    assert not (tmp_path / "bundle").exists()


def test_benchmark_reset_requires_sustained_gravity_settling(tmp_path):
    from assemblybench.assets import convert_released
    from assemblybench.environment import Environment, EnvironmentConfig
    from assemblybench.robot_assets import robot_asset_root

    if not (robot_asset_root() / "hand" / "right_hand.xml").is_file():
        pytest.skip("Install the pinned EFE robot assets to run the physics integration test")
    source = make_source(tmp_path / "source")
    meshes = [trimesh.load(path, process=False) for path in sorted(source.glob("*.obj"))]
    archive = tmp_path / "official.zip"
    prefix = make_released_archive(archive, meshes)
    bundle = convert_released(archive, tmp_path / "bundle", prefix=prefix)
    with Environment(bundle, config=EnvironmentConfig(seed=9, warmup_s=0., privileged=True)) as env:
        observation, info = env.reset()
        assert info["settle_stable_duration_s"] >= 2
        assert info["settle_stable_duration_s"] < info["settle_physics_steps"] * env.model.opt.timestep
        assert not env.data.eq_active.any()
        assert observation["time_s"] == 0.
        settled, settled_info = env.reset()
        np.testing.assert_array_equal(observation["fragments"]["pose"], settled["fragments"]["pose"])
        assert settled_info["settle_stable_duration_s"] == info["settle_stable_duration_s"]


def test_vertex_touching_shells_are_disconnected(tmp_path):
    source = make_source(tmp_path / "source")
    a = trimesh.creation.box((.03, .03, .03))
    b = a.copy()
    b.apply_translation((.03, .03, .03))
    trimesh.util.concatenate((a, b)).export(source / "piece_4.obj")
    with pytest.raises(ValueError, match="'components': 2"):
        convert(source, tmp_path / "bundle")


def test_exact_duplicate_repairs_preserve_surface(tmp_path):
    source = make_source(tmp_path / "source")
    mesh = trimesh.creation.box((.03, .03, .03))
    triangles = np.concatenate((mesh.faces, mesh.faces[:1], [[0, 0, 1]]))
    trimesh.Trimesh(mesh.vertices, triangles, process=False).export(source / "piece_4.obj")
    bundle = convert(source, tmp_path / "bundle", meters_per_unit=1)
    part = bundle.fragments[0]
    assert part.quality["repairs"]["removed_duplicates"] == 1
    assert part.quality["repairs"]["removed_zero_area_faces"] == 1
    assert part.quality["repairs"]["surface_displacement_m"] == 0
    assert len(part.faces) == len(mesh.faces)


def test_floating_anchor_override_is_rejected(tmp_path):
    source = make_source(tmp_path / "source")
    mesh = trimesh.load(source / "piece_8.obj", process=False)
    mesh.apply_translation((0., 0., .06))
    mesh.export(source / "piece_8.obj")
    with pytest.raises(ValueError, match="anchor does not touch"):
        convert(source, tmp_path / "bundle", anchor_id=8)
