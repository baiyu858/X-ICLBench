"""Install an independently audited clean replay and preserve its physics source."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

from gripper_visual import OFFICIAL_X5_SHA256, has_current_appearance, validate_housing_metadata

ROOT = Path(__file__).resolve().parent
EPISODES = ROOT / 'clean_collection/episodes'
CANDIDATES = ROOT / 'reports/replay_candidates'
ARCHIVE = ROOT / 'reports/pre_pathtracing_episodes'
OLD_APPEARANCE = ROOT / 'reports/superseded_wrist_material'
CAMERAS = {'cam_head', 'cam_left_wrist', 'cam_right_wrist', 'cam_left_front', 'cam_right_front'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temp = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def checked(directory, session):
    ep, audit = read(directory/'episode.json'), read(directory/'replay_audit.json')
    validate_housing_metadata(ep)
    expected = {camera: ep['video_frames'] for camera in CAMERAS}
    if not (ep['human_reference']['session_id'] == audit['session'] == session
            and ep['seed'] == audit['seed'] == 16000 + int(session[-3:])
            and ep['asset_manifest'] == read(ROOT/'assets/manifest.json')
            and ep['success'] is True and ep['dataset_validation']['passed'] is True
            and audit['passed'] is True and ep['video_frames'] > 1
            and audit['video_frames'] == audit['depth_rows'] == expected
            and audit['physics_samples'] == ep['steps_completed'] + 1):
        raise ValueError(f'{session}: inconsistent episode or native audit')
    replay = ep['recorded_state_replay']
    if sha(directory/'trajectory.jsonl') != replay['physics_trajectory_sha256']:
        raise ValueError(f'{session}: physics trace hash mismatch')
    if session == 'session_000':
        review = read(ROOT/'reports/top_black_block_diagnosis/icl028_acceptance/session_000.json')
        if (review.get('status') != 'pass' or review.get('schema_version') != 'icl028_reference_control_final'
                or review.get('episode') != session or review.get('asset_sha256') != OFFICIAL_X5_SHA256
                or sha(directory/'video.mp4') != review.get('video_sha256')):
            raise ValueError('Session 000 lacks matching native ICL028 appearance and occlusion review')
    return ep


def exchange(left, right):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(left), -100, os.fsencode(right), 2) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def install(session):
    if not re.fullmatch(r'session_\d{3}', session) or int(session[-3:]) >= 75:
        raise ValueError('Invalid ICL016 session')
    target, candidate, previous = EPISODES/session, CANDIDATES/session, ARCHIVE/session
    ARCHIVE.mkdir(exist_ok=True)
    with (EPISODES.parent/'install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (target/'replay_audit.json').is_file() and has_current_appearance(read(target/'episode.json')):
            checked(target, session)
            print(f'Already installed {target}', flush=True)
            return
        ep = checked(candidate, session)
        replay = ep['recorded_state_replay']
        source = (ROOT/replay['source']).resolve()
        if not source.is_relative_to(ROOT) or sha(source/'trajectory.jsonl') != replay['physics_trajectory_sha256']:
            raise ValueError('Original measured trajectory is missing or changed')
        if sha(source/'video_frames.jsonl') != replay['frame_index_sha256']:
            raise ValueError('Original frame clock changed')
        if target.exists():
            if (target/'replay_audit.json').is_file():
                previous = OLD_APPEARANCE/'installed'/session
                previous.parent.mkdir(parents=True, exist_ok=True)
            if previous.exists() or read(target/'episode.json')['human_reference']['session_id'] != session:
                raise ValueError(f'Cannot archive the existing {session} safely')
            if source == target.resolve():
                replay['source_at_capture'] = replay['source']
                replay['source'] = str(previous.relative_to(ROOT))
                write(candidate/'episode.json', ep)
            exchange(candidate, target)
            try:
                candidate.rename(previous)
            except BaseException:
                exchange(candidate, target)
                if 'source_at_capture' in replay:
                    replay['source'] = replay.pop('source_at_capture')
                    write(candidate/'episode.json', ep)
                raise
        else:
            candidate.rename(target)
        checked(target, session)
        print(f'Installed and verified {target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session')
    install(parser.parse_args().session)
