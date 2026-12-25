"""Validate the published ICL025 data read back from NAS."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit
from publish_dataset import CORE, HARD, PROFILES, REPORT, SESSIONS, TARGET, VIDEOS
from publish_dataset import digest, read, verify_structure
from scene import ROOT, write_json
from verify_recorded_payloads import CheckedMP4Reader, verify_episode


def readback(relative, expected, destination=None):
    origin = TARGET / relative
    if destination is None:
        actual = digest(origin)
    else:
        if not origin.is_file() or origin.is_symlink():
            raise ValueError(f'Missing regular NAS file: {relative}')
        sha = hashlib.sha256()
        size = 0
        with origin.open('rb') as incoming, destination.open('wb') as outgoing:
            for data in iter(lambda: incoming.read(2**20), b''):
                sha.update(data)
                size += len(data)
                outgoing.write(data)
        actual = {'bytes': size, 'sha256': sha.hexdigest()}
    if actual != expected:
        raise ValueError(f'NAS length or SHA-256 mismatch: {relative}')


def check(headers, index):
    sources = {
        profile: {row['session_id']: row for row in read(
            ROOT / 'layouts' / ('human_layouts.json' if profile == 'clean' else 'human_hard_layouts.json'))}
        for profile in PROFILES
    }
    grouped = defaultdict(dict)
    other = {}
    for relative, expected in headers.items():
        key = Path(relative)
        if key.is_absolute() or '..' in key.parts:
            raise ValueError(f'Invalid path in release manifest: {key}')
        if key.parts[0] in PROFILES and len(key.parts) == 3:
            grouped['/'.join(key.parts[:2])][key.name] = expected
        elif key.parts[0] not in PROFILES:
            other[relative] = expected
        else:
            raise ValueError(f'Unexpected episode manifest path: {key}')
    expected_paths = {f'{profile}/{session}' for profile in PROFILES for session in SESSIONS}
    observed = {f'{profile}/{item.name}' for profile in PROFILES
                for item in (TARGET / profile).iterdir() if item.is_dir() and not item.is_symlink()}
    if set(grouped) != expected_paths or observed != expected_paths or {item['path'] for item in index} != expected_paths:
        raise ValueError('Wrong Clean or Hard session inventory')
    if len(index) != 150 or len({item['human_preview_id'] for item in index}) != 150:
        raise ValueError('Wrong release index count or duplicate human reference')

    def check_episode(item):
        name = item['path']
        files = grouped[name]
        expected = CORE | {'layout.json'}
        if item['profile'] == 'hard':
            expected |= HARD | {'hard_scene_replay.usda'}
        observed_names = {entry.name for entry in (TARGET / name).iterdir()}
        if observed_names != set(files) or not expected <= observed_names:
            raise ValueError(f'Unexpected or missing episode files at {name}')
        with TemporaryDirectory(prefix='nas_audit_', dir=REPORT) as folder:
            copy = Path(folder) / name
            copy.mkdir(parents=True)
            for filename, expected_file in files.items():
                readback(f'{name}/{filename}', expected_file, copy / filename)
            verify_structure(copy, item, published=True)
            source = sources[item['profile']][item['session']]
            result = verify_episode(copy, source)
        return {'path': name, 'profile': item['profile'], 'file_checksums': len(files), **result}

    results = []
    errors = []
    files_verified = 0
    with (patch.object(audit, 'MP4Reader', CheckedMP4Reader),
          patch.object(audit.imageio, 'get_reader', CheckedMP4Reader),
          ThreadPoolExecutor(max_workers=8) as pool):
        futures = {pool.submit(check_episode, item): ('episode', item['path']) for item in index}
        futures.update({pool.submit(readback, name, expected): ('file', name)
                        for name, expected in other.items()})
        for future in as_completed(futures):
            kind, name = futures[future]
            try:
                result = future.result()
            except Exception as error:
                errors.append({'path': name, 'error': f'{type(error).__name__}: {error}'})
                print(errors[-1], flush=True)
            else:
                if kind == 'episode':
                    files_verified += result['file_checksums']
                    results.append(result)
                    if len(results) % 10 == 0:
                        print(f'NAS payloads verified {len(results)}/150', flush=True)
                else:
                    files_verified += 1
    return results, errors, files_verified


def main():
    for name in ('SHA256_MANIFEST.json', 'DATASET_INDEX.jsonl', 'UPLOAD_VERIFICATION.json'):
        if (TARGET / name).read_bytes() != (REPORT / name).read_bytes():
            raise ValueError(f'NAS release metadata mismatch: {name}')
    manifest = read(REPORT / 'SHA256_MANIFEST.json')
    index = [json.loads(line) for line in (REPORT / 'DATASET_INDEX.jsonl').read_text().splitlines()]
    results, errors, count = check(manifest['files'], index)
    splits = dict(Counter(row['profile'] for row in results))
    totals = Counter()
    for row in results:
        totals.update(mp4_files=len(VIDEOS), rgb_frames=len(VIDEOS)*row['frames_per_camera'],
                      depth_files=1, depth_rows=row['depth_rows'], joint_files=1, ee_pose_files=1,
                      ee_delta_files=1, rows_per_trajectory_type=row['rows_per_trajectory'],
                      layout_files=1, seed_files=1)
    passed = (not errors and splits == {'clean': 75, 'hard': 75}
              and count == len(manifest['files']) and totals['rgb_frames'] == totals['depth_rows'])
    report = {'passed': passed, 'nas_path': str(TARGET), 'checked_at': datetime.now(timezone.utc).isoformat(),
              'profiles': splits, 'files_readback_verified': count, 'totals': dict(totals),
              'errors': sorted(errors,key=lambda row: row['path']),
              'episodes': sorted(results,key=lambda row: row['path'])}
    write_json(REPORT / 'NAS_PAYLOAD_RECHECK.json', report)
    print({k: v for k, v in report.items() if k != 'episodes'}, flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    with (REPORT / 'recheck.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(main())
