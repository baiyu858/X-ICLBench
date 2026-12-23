"""Independent source, task, timing and storage acceptance for an ICL061 hard sample."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def dump(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def validate(out, *, require_visual_review=True):
    from franka_config import load_task_bundle
    from icl061_finalize import finalize
    from icl061_modalities import VIDEO_FILES
    from icl061_scene import tabletop_layout

    out = Path(out).resolve()
    r = read(out / 'result.json')
    row = r['plan_case']
    assert row['split'] == 'hard'
    assert r['status'] == 'completed' and r['robot_task_success'] and r['official_reward'] == 1
    assert not r.get('cleanup_errors') and not read(out / 'writers_closed.json')['errors']
    n = r['frames']
    assert 2 <= n < 720 and r['fps'] == 30 and r['physics_dt_s'] == .004
    sha = hashlib.sha256((out / 'franka_config_input.yml').read_bytes()).hexdigest()
    common = load_task_bundle(out / 'franka_config_input.yml')['common']
    assert common['_sha256'] == sha == row['franka_config_sha256']
    source = read(row['layout'])
    assert hashlib.sha256(Path(row['layout']).read_bytes()).hexdigest() == row['layout_sha256']
    assert read(out / 'layout.json') == tabletop_layout(source, common)
    h = read(out / 'hard_source_readback.json')
    assert h['passed'] and h['source_episode'] == Path(row['source_hard_scene']).parent.name
    assert h['source_table'] == source['Table']
    assert len(h['distractors']) == len(read(row['source_hard_scene'])['distractors'])
    assert all(x['source_bounds_agree'] for x in h['distractors'])
    assert h['physics_rebind']['passed'] and h['physics_rebind']['same_actors']
    assert 'Ego2SimTableAppearance' in h['table_material']
    assert read(out / 'sensor_scene_readback.json')['passed']
    stand = read(out / 'camera_stand_used.json')
    assert stand['style'] == 'level_table_native_flat_base'
    assert stand['upper_camera_geometry_unchanged'] and not stand['head_sensor_pose_changed']
    assert not stand['added_clamp'] and not stand['extra_top_mount']
    assert abs(stand['base_bottom_z_m'] - stand['support_surface_z_m']) < 1e-6
    sheet = r['equation_support']
    assert hashlib.sha256((out / 'equation_support.usd').read_bytes()).hexdigest() == sheet['sha256']
    assert sheet['official_pad_colliders_retained']
    trace = [json.loads(x) for x in (out / 'action_trace.jsonl').read_text().splitlines()]
    assert len(trace) == n and [x['frame'] for x in trace] == list(range(n))
    phases = [x['phase'] for x in trace]
    required = ['start', 'approach', 'grasp', 'close', 'lift', 'carry', 'place', 'release', 'retreat', 'pre_home_side', 'home', 'final_settle']
    assert all(p in phases for p in required)
    assert [phases.index(p) for p in required] == sorted(phases.index(p) for p in required)
    assert phases[-60:] == ['final_settle'] * 60
    positions = np.array([x['selected_object_pose'] for x in trace])
    assert np.isfinite(positions).all()
    lift = positions[[i for i, x in enumerate(phases) if x.startswith('lift')], 2].max() - positions[0, 2]
    assert lift > .04
    final_drift = float(np.linalg.norm(positions[-60:] - positions[-1], axis=1).max())
    assert final_drift < .003, final_drift
    f = r['final_task_state']
    assert max(f['arm_home_max_error_rad'].values()) < .04
    assert all(min(q) > .035 for q in f['grippers_m'].values())
    low, high = np.array(f['destination_bounds_m'])
    assert np.all(positions[-1, :2] >= low[:2] - .015) and np.all(positions[-1, :2] <= high[:2] + .015)
    alignment = finalize(out, n)
    videos = {}
    for name, file in VIDEO_FILES.items():
        s = read_probe = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=codec_name,nb_read_frames,width,height,r_frame_rate,avg_frame_rate,duration:format=duration',
            '-of', 'json', str(out / file)], text=True))
        s = s['streams'][0]
        assert s['codec_name'] == 'h264' and (s['width'], s['height']) == (640, 480)
        assert int(s['nb_read_frames']) == n
        for field in ['r_frame_rate', 'avg_frame_rate']:
            a, b = map(int, s[field].split('/')); assert a / b == 30
        duration = float(s['duration'])
        assert duration < 24 and abs(duration - n / 30) < .001
        assert float(read_probe['format']['duration']) < 24
        videos[name] = dict(file=file, frames=n, fps=30, duration_s=duration, codec='h264', resolution=[640, 480])
    if not (out / 'franka_metadata.json').exists():
        from validate_storage_v2 import validate_storage
        validate_storage(out)
    storage = read(out / 'storage_validation.json'); assert storage['passed'] and storage['frames'] == n
    from franka_config.t32_json import align_episode, validate_json
    align_episode(out)
    public = validate_json(out); assert public['passed']
    visual = read(out / 'visual_review.json') if (out / 'visual_review.json').exists() else dict(passed=False, status='pending')
    passed = bool(visual['passed'] or not require_visual_review)
    report = dict(passed=passed, data_checks_passed=True, visual_review=visual, split='hard', source_episode=row['source_episode'], frames=n,
                  duration_s=n / 30, exclusive_limit_s=24, complete_task=True, official_reward=1,
                  final_stable_frames=60, selected_token_lift_m=float(lift), final_token_drift_m=final_drift,
                  both_arms_home=f['arm_home_max_error_rad'], grippers_open=f['grippers_m'],
                  source_scene_verified=True, five_streams=videos, storage=storage, public_json=public,
                  warmup_alignment=alignment, human_sample_review='pending')
    dump(out / 'validation.json', report)
    r = read(out / 'result.json')
    r.update(accepted=passed, output_complete=True, split='hard', source_episode=row['source_episode'],
             episode_id=row['episode_id'], duration_s=n / 30, dataset_validation=report,
             recording_protocol='t32_nearest_tick_250hz_v1', human_sample_review='pending')
    dump(out / 'result.json', r)
    dump(out / 'ICL061_episode_000.json', r)
    if visual['passed']:
        dump(out / 'sample_ready.json', dict(accepted=True, human_sample_review='pending', validation='validation.json', source_episode=row['source_episode']))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__); p.add_argument('output', type=Path)
    print(json.dumps(validate(p.parse_args().output), indent=2))
