"""Complete video encoding after an already verified physics replay."""
import argparse
import math
import os
from pathlib import Path
import shutil

from shared_runtime.five_camera_dataset import export_trajectories, validate_dataset

from collect import REPORTS, ROOT, accept, copy_replay_inputs, read, save
from revision import DATASET_REVISION
from video import encode_rgb, use_frame_probe


def finalize_recording(captured, planned):
    capture_roots = (REPORTS, ROOT / 'reports/hard_collection')
    plan_roots = (ROOT / 'reports', ROOT / 'datasets/clean')
    if not (any(captured.resolve().is_relative_to(root) for root in capture_roots)
            and any(planned.resolve().is_relative_to(root) for root in plan_roots)):
        raise ValueError('Recording and plan must be in the task’s collection directories')
    result = read(captured / 'result.json')
    original = read(planned / 'result.json')
    error = result.get('error', '')
    encoding = error.startswith('recorder:') and 'FFmpeg exited' in error
    decoding = error.startswith('dataset:') and 'encoded video count/FPS mismatch' in error
    if not (encoding or decoding or result.get('capture_pending_encoding')):
        raise ValueError(f'No recoverable encoding failure recorded in {captured}')
    if not (result.get('replay') and result.get('replayed_start_confirmed') and result.get('complete_task')
            and result.get('dataset_revision') == DATASET_REVISION and result.get('toaster_variant') == 2
            and original.get('complete_task') and original.get('success')
            and original['layout_sha256'] == result['layout_sha256']
            and result['replay_deviation_m'] <= .025):
        raise ValueError(f'Physical replay prerequisites failed in {captured}')
    completed, = [row for row in result['replay_events'] if row['stage'] == 'replay_complete']
    with (planned / 'commands.jsonl').open() as commands:
        steps = sum(1 for _ in commands)
    if completed['step'] != steps or not math.isclose(steps * result['physics_dt_s'], result['motion_duration_s']):
        raise ValueError(f'Physics replay did not run every saved command in {captured}')
    original_result = captured / 'pre_recovery_result.json'
    if (encoding or decoding) and not original_result.exists():
        shutil.copy2(captured / 'result.json', original_result)
    for camera in result['camera_videos'].values():
        file = captured / camera['file']
        if file.is_file():
            continue
        raw = file.with_suffix('.rgb24.gz')
        if not raw.is_file():
            raise ValueError(f'Missing RGB spool for {file.name}')
        encode_rgb(raw, file, (480, 640, 3), 30, camera['frames'])
    frames, = {cam['frames'] for cam in result['camera_videos'].values()}
    if not (captured / 'joint.parquet').is_file():
        result['trajectory_export'] = export_trajectories(captured)
    with use_frame_probe():
        result['dataset_validation'] = validate_dataset(captured, result, frames, steps)
    result.update(success=True, encoding_recovered=encoding or decoding)
    result.pop('capture_pending_encoding', None)
    result.pop('error', None)
    result.pop('traceback', None)
    save(captured / 'result.json', result)
    copy_replay_inputs(planned, captured)
    return result, frames


def repair(parent):
    parent.resolve().relative_to(REPORTS.resolve())
    captured, planned = parent / 'capture', parent / 'planned'
    if (captured / 'acceptance.json').exists():
        return
    attempt = read(parent / 'attempt.json')
    result, frames = finalize_recording(captured, planned)
    proof = accept(attempt['gpu'], attempt['family'], attempt['seed'], captured, captured, 0, result, 0, result)
    if not proof['accepted']:
        raise RuntimeError(f'Repaired recording did not pass acceptance: {captured}')
    save(parent / 'recovery.json', proof)
    print(f"Recovered {parent.name}: {frames} synchronized five-camera frames", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempts', nargs='*', type=Path)
    parser.add_argument('--finalize', nargs=2, type=Path, metavar=('CAPTURE', 'PLAN'))
    args = parser.parse_args()
    os.environ.setdefault('IMAGEIO_FFMPEG_EXE', str(ROOT / 'tools/ffmpeg.sh'))
    if args.finalize:
        finalize_recording(*args.finalize)
    for path in args.attempts:
        repair(path)
