"""Task reward plus independent five-camera, layout and public-schema acceptance."""
import hashlib
import json
from pathlib import Path
import subprocess


def read(p):
    return json.loads(Path(p).read_text())


def dump(p, d):
    Path(p).write_text(json.dumps(d, indent=2) + '\n')


def validate_and_publish(output, row, manifest):
    out = Path(output)
    if (out / 'publication_ready.json').exists():
        return read(out / 'result.json')
    result = read(out / 'result.json')
    assert result.get('robot_task_success') and result.get('official_reward') == 1
    assert result.get('status') == 'completed' and not result.get('cleanup_errors')
    assert (out / 'writers_closed.json').is_file()
    assert result['fps'] == 30 and result['frames'] >= 2
    common_sha = hashlib.sha256((out / 'franka_config_input.yml').read_bytes()).hexdigest()
    assert common_sha == row['franka_config_sha256'] == manifest['common_config_sha256']
    from icl061_scene import tabletop_layout
    from franka_config import load_task_bundle
    common = load_task_bundle()['common']
    assert common['_sha256'] == common_sha
    source = read(row['layout'])
    expected = tabletop_layout(source, common)
    actual = read(out / 'layout.json')
    for section in ('Rigid', 'Geometry'):
        assert actual.get(section, {}) == expected.get(section, {}), 'Task objects changed from frozen X5 layout'
    assert actual['Table'] == expected['Table']
    assert result['answer']['selected_label'] == row['selected_label']
    stand = read(out / 'camera_stand_used.json')
    assert stand['style'] == 'level_table_native_flat_base'
    assert stand['implementation_sha256'] == manifest['stand_implementation_sha256']
    assert stand['upper_camera_geometry_unchanged'] and not stand['head_sensor_pose_changed']
    assert not stand['added_clamp'] and not stand['extra_top_mount']
    assert abs(stand['base_bottom_z_m'] - stand['support_surface_z_m']) < 1e-6
    sheet = result['equation_support']
    pads = [o for group in source['Geometry'].values() for o in group if str(o.get('label', '')).startswith('mat')]
    assert hashlib.sha256((out / 'equation_support.usd').read_bytes()).hexdigest() == sheet['sha256']
    assert sheet['source_code_sha256'] == '498df859b9c023c222190ad7e1288170567c8e8c1ae6e327c95a563888e2cc28'
    assert sheet['hidden_pad_count'] == len(pads) and sheet['official_pad_colliders_retained']
    assert abs(sheet['visual_width_m'] - ((len(pads)-1)*.085+.10)) < 1e-8
    assert abs(sheet['visual_depth_m'] - .20) < 1e-8
    from icl061_finalize import finalize
    finalize(out, result['frames'])
    from icl061_modalities import VIDEO_FILES
    assert {p.name for p in out.glob('*.mp4')} == set(VIDEO_FILES.values())
    for name in VIDEO_FILES.values():
        stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames',
            '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames,width,height,r_frame_rate',
            '-of', 'json', str(out/name)], text=True, timeout=120))['streams'][0]
        assert int(stream['nb_read_frames']) == result['frames']
        assert (stream['width'], stream['height']) == (640, 480)
        top, bottom = map(int, stream['r_frame_rate'].split('/'))
        assert top / bottom == 30
    # The pre-adapter storage validator is idempotent via its persisted checkpoint.
    if not (out / 'franka_metadata.json').exists():
        from validate_storage_v2 import validate_storage
        validate_storage(out)
    assert read(out / 'storage_validation.json')['passed']
    from franka_config.t32_json import align_episode, validate_json
    align_episode(out)
    public = validate_json(out)
    assert public['passed']
    assert not list(out.rglob('*.hdf5')) and not list(out.rglob('*.h5'))
    correspondence = dict(passed=True, layout_sha256=row['layout_sha256'],
        x5_source_sha256=row['source_sha256'], source_session=row['human_alignment']['source_session'],
        task_objects='unchanged; shared tabletop height adaptation only',
        canonical_sha256=common_sha)
    dump(out / 'x5_correspondence.json', correspondence)
    validation = dict(passed=True, official_reward=1, real_task_success=True,
        five_rgb_streams=True, five_depth_streams=True, layout_correspondence=True,
        camera_stand=True, white_equation_sheet=True, public_json=True,
        storage_schema=True, frames=result['frames'])
    dump(out / 'validation.json', validation)
    result = read(out / 'result.json')
    result.update(accepted=True, output_complete=True, public_json_validation=public,
        dataset_validation=validation, split='clean', episode_id=row['episode_id'],
        episode_name=f"episode_{row['episode_id']:03d}",
        recording_protocol='t32_nearest_tick_250hz_v1')
    dump(out / 'result.json', result)
    original = out / 'ICL061_episode_000.json'
    if original.exists():
        original.unlink()
    dump(out / f"ICL061_episode_{row['episode_id']:03d}.json", result)
    dump(out / 'publication_ready.json', dict(accepted=True, frames=result['frames'],
        public_json=True, validation='validation.json', storage='storage_validation.json'))
    return result
