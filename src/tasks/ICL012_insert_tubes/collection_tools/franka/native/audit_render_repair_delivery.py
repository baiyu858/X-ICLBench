"""Bind the complete repair delivery to source trajectories and NAS receipts."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from guard import atomic

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / 'reports/render_repair'
NAS = '/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(partial=False):
    records = load(TASK / 'inputs/franka/manifest.json')['records']
    expected = {}
    for row in records:
        scene = load(TASK / 'inputs/franka' / row['case'] / 'effective_scene.json')
        expected[scene['output_relpath']] = row['case']
    assert len(expected) == 150
    receipts = [load(path) for path in (REPORTS / 'nas_uploads').glob('*.json')]
    if not partial:
        assert load(REPORTS / 'progress.json')['phase'] == 'complete'
        assert len(receipts) == 150
    rows, durations, timings, seen = [], [], [], set()
    for receipt in sorted(receipts, key=lambda x: (x['split'], x['episode'])):
        rel = receipt['split'] + '/' + receipt['episode']
        assert rel not in seen
        seen.add(rel)
        case = expected[rel]
        assert receipt['status'] == 'verified' and receipt['source_episode'] == case
        assert receipt['nas_path'] == NAS + '/' + rel
        assert receipt['local_cleanup']['completed']
        manifest = receipt['manifest']
        assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == receipt['manifest_id']
        assert receipt['total_bytes'] == sum(x['size'] for x in manifest.values())
        assert receipt['file_count'] == len(manifest)
        kept = REPORTS / 'delivered' / rel
        for path in kept.iterdir():
            assert path.is_file() and not path.is_symlink()
            assert manifest[path.name] == {'size': path.stat().st_size, 'sha256': digest(path)}, path
        result = load(kept / 'result.json')
        validation = load(kept / 'validation.json')
        storage = load(kept / 'storage_validation.json')
        replay = load(kept / 'render_replay_validation.json')
        assert result['accepted'] and result['status'] == 'completed'
        assert result['source_episode'] == case and validation['passed'] and storage['passed']
        assert all(validation['checks'].values())
        assert replay['accepted'] and replay['original_physics_and_planning_reused']
        assert replay['physics_steps_during_render_playback'] == 0
        assert replay['source_nas'] == NAS + '_bak/' + rel
        assert replay['task_validation_passed'] and replay['synchronized_storage_passed']
        assert replay['render_transport']['fabric_enabled'] is False
        assert replay['render_transport']['usd_pose_writes'] is True
        assert set(replay['synchronized_replaced_modalities']) == {'five_RGB_videos', 'five_depth_streams', 'camera_pose'}
        assert manifest['extensions/render_repair/render_replay_synced.py']['sha256'] == replay['renderer_script_sha256']
        original = load(TASK / 'reports/nas_uploads' / (receipt['split'] + '_' + receipt['episode'] + '.json'))
        for name in ('joint.parquet', 'action.parquet', 'ee_pose.parquet', 'ee_delta.parquet', 'task_trace.jsonl', 'video_frames.jsonl'):
            assert manifest[name] == replay['source_manifest'][name] == original['manifest'][name], (rel, name)
        assert manifest['source_result.json'] == original['manifest']['result.json']
        frames = replay['frames']
        assert frames == result['frames'] == storage['frames']
        assert storage['depth_rows'] == storage['camera_pose_rows'] == frames * 5
        videos = validation['videos']
        assert len(videos) == 5
        for video in videos.values():
            assert video['codec_name'] == 'h264' and (video['width'], video['height']) == (640, 480)
            assert video['r_frame_rate'] == '30/1' and int(video['nb_read_frames']) == frames
            assert float(video['duration']) < 40
        duration = frames / 30
        assert duration < 40 and abs(duration - replay['duration_s']) < 1e-8
        durations.append(duration)
        timing = load(REPORTS / 'timing' / (receipt['split'] + '_' + receipt['episode'] + '.json'))
        if timing.get('total_s') is not None:
            timings.append(timing['total_s'])
        rows.append(dict(source_episode=case, output_relpath=rel, nas_path=receipt['nas_path'],
                         source_nas=replay['source_nas'], frames=frames, duration_s=duration,
                         manifest_id=receipt['manifest_id'], files=manifest,
                         total_bytes=receipt['total_bytes'], verified_unix=receipt['verified_unix'],
                         local_cleaned=True, task_and_storage_validated=True,
                         original_state_files_unchanged=True, physics_steps_during_replay=0,
                         renderer_script_sha256=replay['renderer_script_sha256']))
    if not partial:
        assert seen == set(expected)
    report = dict(status='partial_checkpoint' if partial else 'local_delivery_audit_passed',
                  task='ICL012_insert_tubes', generated_unix=time.time(), nas_root=NAS,
                  preserved_backup_root=NAS + '_bak', delivered_count=len(rows), expected_count=150,
                  split_counts={s: sum(r['output_relpath'].startswith(s + '/') for r in rows) for s in ('clean', 'hard')},
                  total_bytes=sum(r['total_bytes'] for r in rows),
                  duration_s=dict(min=min(durations), max=max(durations), mean=statistics.mean(durations)),
                  measured_success_cycle_s=dict(count=len(timings), mean=statistics.mean(timings)),
                  nature='Original physical trajectories reused; five RGB, depth and camera pose synchronously rendered again',
                  human_review='No user visual approval claimed for this repair batch', episodes=rows)
    target = REPORTS / ('delivery_checkpoint.json' if partial else 'final_delivery_audit.json')
    atomic(target, report)
    if not partial:
        atomic(REPORTS / 'source_output_mapping.json',
               {r['source_episode']: dict(output_relpath=r['output_relpath'], source_nas=r['source_nas'],
                                         nas_path=r['nas_path']) for r in rows})
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial', action='store_true')
    audit(parser.parse_args().partial)
