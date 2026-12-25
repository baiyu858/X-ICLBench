"""Publish the audited ICL016 data and verify the bytes read back from NAS."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

from install_replay import ROOT, read, sha, write


TARGET = Path('/nas/ouziyi/datasets/sim/ICL016_unscrew_bottle_cap')
STAGING = TARGET / '.incoming_icl016_20261126'
REPORT = ROOT / 'reports/nas_upload'
SESSIONS = tuple(f'session_{index:03d}' for index in range(75))
VIDEO_NAMES = {
    'cam_head': 'video.mp4',
    'cam_left_wrist': 'video_left_wrist.mp4',
    'cam_right_wrist': 'video_right_wrist.mp4',
    'cam_left_front': 'video_left_front.mp4',
    'cam_right_front': 'video_right_front.mp4',
}
TRAJECTORIES = {'joint.parquet': 8, 'ee_pose.parquet': 7, 'ee_delta.parquet': 6}
REQUIRED = set(VIDEO_NAMES.values()) | set(TRAJECTORIES) | {
    'depth.parquet', 'trajectory.jsonl', 'video_frames.jsonl', 'episode.json', 'replay_audit.json'}
HARD_REQUIRED = {'hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json'}
SHARED_ASSETS = Path('/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/shared_runtime/assets/distractors')


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def verify_structure(directory, expected):
    from pyarrow.parquet import ParquetFile

    ep = read(directory / 'episode.json')
    if (ep['seed'] != expected['seed'] or ep['seed'] != 16000 + expected['index']
            or ep['human_reference']['session_id'] != expected['session']
            or ep['success'] is not True or not ep['layout']['Rigid']):
        raise ValueError(f'{directory}: invalid source layout, seed or success')
    frames = ep['video_frames']
    steps = ep['steps_completed'] + 1
    if (expected['frames'] != frames or expected['steps'] != steps
            or {camera: record['file'] for camera, record in ep['camera_videos'].items()} != VIDEO_NAMES
            or any(record['frames'] != frames for record in ep['camera_videos'].values())):
        raise ValueError(f'{directory}: camera or physics timeline differs from audit')
    depth = ParquetFile(directory / 'depth.parquet')
    if depth.metadata.num_rows != 5 * frames or not {
        'frame_idx', 'cam_name', 'depth_width', 'depth_height', 'depth_data', 'depth_dtype',
        'depth_scale_m', 'aligned_depth_to_color',
    }.issubset(depth.schema_arrow.names):
        raise ValueError(f'{directory}: depth rows or schema differ from audit')
    for file_name, width in TRAJECTORIES.items():
        parquet = ParquetFile(directory / file_name)
        columns = {'frame_idx', 'timestamp'} | {f'{side}_{i}' for side in ('left', 'right') for i in range(width)}
        if parquet.metadata.num_rows != steps or set(parquet.schema_arrow.names) != columns:
            raise ValueError(f'{directory}: invalid trajectory schema or rows in {file_name}')
    if expected['profile'] == 'hard':
        plan = read(directory / 'hard_scene.json')
        if (plan != ep['hard_scene'] or not 9 <= len(plan['distractors']) <= 11
                or ep['hard_seed'] != 16100 + expected['index']
                or plan['table']['kind'] != 'solid' or plan['table']['texture_file'] is not None
                or sha(directory / plan['overrides_file']) != plan['overrides_sha256']
                or sha(directory / plan['catalog']['snapshot_file']) != plan['catalog']['sha256']):
            raise ValueError(f'{directory}: inconsistent Hard scene')
    return ep


def objects_for_assets(assets):
    files = {}
    path_map = {}

    def record(path, expected_hash=None):
        path = Path(path)
        relative = Path('assets/distractors') / path.relative_to(SHARED_ASSETS)
        old = files.setdefault(relative, (path, expected_hash))
        if old != (path, expected_hash):
            raise ValueError(f'Conflicting shared asset dependency at {path}')
        return relative

    for asset in assets.values():
        path = Path(asset['resolved_path'])
        path_map[str(path)] = record(path, asset['sha256']).as_posix()
        for name, checksum in asset.get('dependencies', {}).items():
            record(Path(asset['catalog_directory']) / name, checksum)
    hdr = Path('/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/Background/brown_photostudio_02_4k.hdr')
    hdr_dest = Path('assets/Background') / hdr.name
    path_map[str(hdr)] = hdr_dest.as_posix()
    files[hdr_dest] = (hdr, None)
    for part in read(ROOT / 'assets/manifest.json')['parts'].values():
        path = Path(part['path'])
        files[path] = (ROOT / path, part['sha256'])
        metadata = path.with_name('metadata.json')
        files[metadata] = (ROOT / metadata, None)
    files[Path('assets/manifest.json')] = (ROOT / 'assets/manifest.json', None)
    return files, path_map


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def place_file(base, relative, source, expected_hash=None):
    """Write atomically, preserving an existing file only if its bytes match."""
    destination = base / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f'.{destination.name}.{uuid4().hex}.partial')
    if isinstance(source, bytes):
        size = len(source)
        checksum = hash_bytes(source)
        if not destination.exists():
            with temp.open('xb') as stream:
                stream.write(source)
                stream.flush()
                os.fsync(stream.fileno())
    else:
        size = source.stat().st_size
        if destination.exists():
            checksum = sha(source)
        else:
            digest = hashlib.sha256()
            with source.open('rb') as origin, temp.open('xb') as stream:
                for chunk in iter(partial(origin.read, 2**20), b''):
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
                if stream.tell() != size:
                    raise ValueError(f'Source size changed while copying {source}')
            checksum = digest.hexdigest()
    if expected_hash is not None and checksum != expected_hash:
        raise ValueError(f'Source checksum differs from recorded digest: {source}')
    if temp.is_file():
        temp.rename(destination)
    if destination.stat().st_size != size or sha(destination) != checksum:
        raise ValueError(f'NAS readback mismatch: {destination}')
    return relative.as_posix(), {'bytes': size, 'sha256': checksum}


def run():
    REPORT.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(exist_ok=True)
    completed = {}
    sources, assets, expected_episodes = {}, {}, []
    for profile in ('clean', 'hard'):
        origin = ROOT / f'{profile}_collection'
        audit = read(origin / 'delivery_audit.json')
        audited = {row['session']: row for row in audit['episodes']}
        observed = {folder.name for folder in (origin / 'episodes').iterdir()}
        if audit['passed'] != 75 or set(audited) != set(SESSIONS) or observed != set(SESSIONS):
            raise ValueError(f'{profile}: source inventory or audit incomplete')
        profile_path = Path(profile)
        sources[Path('validation') / f'{profile}_delivery_audit.json'] = (origin / 'delivery_audit.json', None)
        for index, session in enumerate(SESSIONS):
            directory = origin / 'episodes' / session
            listing = {file.name: file for file in directory.iterdir()}
            row = audited[session]
            required = REQUIRED | (HARD_REQUIRED if profile == 'hard' else set())
            if (not row['passed'] or not required <= set(listing)
                    or set(file for file in listing if file.endswith('.mp4')) != set(VIDEO_NAMES.values())
                    or any(not path.is_file() or path.is_symlink() or path.stat().st_size == 0
                           for path in listing.values())):
                raise ValueError(f'{directory}: source files do not match the delivery contract')
            expected = dict(profile=profile, session=session, index=index, seed=row['seed'],
                            frames=row['video_frames']['cam_head'], steps=row['physics_samples'])
            ep = verify_structure(directory, expected)
            base = profile_path / session
            for name, path in listing.items():
                sources[base / name] = (path, None)
            sources[base / 'layout.json'] = (json_bytes(ep['layout']), None)
            seeds = dict(seed=ep['seed'], episode_index=index, session_id=session, profile=profile,
                         human_preview_id=ep['human_reference']['preview_id'])
            if profile == 'hard':
                plan = ep['hard_scene']
                seeds.update(hard_seed=ep['hard_seed'], hard_scene_seed=plan['seed'],
                             dataset_split=plan['config']['clutter_split'])
                for item in plan['distractors']:
                    asset = item['asset']
                    assets[asset['resolved_path']] = asset
            sources[base / 'seed.json'] = (json_bytes(seeds), None)
            expected_episodes.append({**expected, 'path': base.as_posix(), 'seeds': seeds})

    asset_files, asset_map = objects_for_assets(assets)
    sources.update(asset_files)
    sources[Path('ASSET_PATH_MAP.json')] = (json_bytes(asset_map), None)
    sources[Path('validation/clean_recheck_2026-11-26.json')] = (
        ROOT / 'reports/clean_recheck_2026-11-26.json', None)
    sources[Path('validation/hard_batch_plan.json')] = (ROOT / 'hard_collection/batch_plan.json', None)
    for ep in expected_episodes:
        if ep['profile'] != 'hard':
            continue
        base = Path(ep['path'])
        original = sources[base / 'hard_scene_overrides.usda'][0].read_text()
        portable = original
        for old, new in asset_map.items():
            portable = portable.replace(f'@{old}@', f'@{os.path.relpath(new, base)}@')
        sources[base / 'hard_scene_replay.usda'] = (portable.encode(), None)
    sources[Path('DATASET_INDEX.jsonl')] = (
        ''.join(json.dumps(ep, ensure_ascii=False) + '\n' for ep in expected_episodes).encode(), None)
    sources[Path('README.md')] = (
        (REPORT / 'README.md').read_bytes(), None)
    print(f'Preflight passed: {len(expected_episodes)} episodes, {len(sources)} files', flush=True)

    # Each complete top-level item is published after the staged dataset passes.
    # On resume, verify already published items in place and copy the rest to staging.
    def copy(entry):
        relative, (source, expected_hash) = entry
        base = TARGET if (TARGET / relative.parts[0]).exists() else STAGING
        if base == TARGET and not (base / relative).is_file():
            raise ValueError(f'Existing published item has unexpected contents: {base / relative}')
        return place_file(base, relative, source, expected_hash)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(copy, entry) for entry in sources.items()]
        for work in as_completed(futures):
            name, result = work.result()
            completed[name] = result
            if len(completed) % 500 == 0 or len(completed) == len(sources):
                print(f'Copied and verified {len(completed)}/{len(sources)} files', flush=True)

    profiles = Counter()
    for expected in expected_episodes:
        profile = expected['profile']
        base = TARGET if (TARGET / profile).exists() else STAGING
        directory = base / expected['path']
        ep = verify_structure(directory, expected)
        if (read(directory / 'seed.json') != expected['seeds']
                or read(directory / 'layout.json') != ep['layout']):
            raise ValueError(f'{directory}: layout or seed sidecar differs from verified metadata')
        profiles[profile] += 1
    counts = dict(profiles)
    if counts != {'clean': 75, 'hard': 75}:
        raise ValueError(f'Unexpected profile totals: {counts}')
    manifest = dict(task_id='ICL016', profiles=counts,
                    files=dict(sorted(completed.items())))
    write(REPORT / 'SHA256_MANIFEST.json', manifest)
    manifest_path = Path('SHA256_MANIFEST.json')
    manifest_root = TARGET if (TARGET / manifest_path).exists() else STAGING
    place_file(manifest_root, manifest_path, REPORT / manifest_path)
    # Publish assets and indexes first, then the two 75-episode directories.
    top_level = {relative.parts[0] for relative in sources} | {manifest_path.name}
    unexpected = {p.name for p in STAGING.iterdir()} - top_level
    if unexpected:
        raise ValueError(f'Unexpected items in staging: {sorted(unexpected)}')
    for name in sorted(top_level - {'clean', 'hard'}) + ['clean', 'hard']:
        item = STAGING / name
        if item.exists():
            if (TARGET / name).exists():
                raise FileExistsError(TARGET / name)
            item.rename(TARGET / name)
    for profile in counts:
        directories = sorted(p.name for p in (TARGET / profile).iterdir())
        if directories != list(SESSIONS):
            raise ValueError(f'{profile}: wrong NAS session inventory')
    summary = dict(task_id='ICL016', destination=str(TARGET), episode_counts=counts,
                   videos=5 * len(expected_episodes), depth_rows=sum(5 * ep['frames'] for ep in expected_episodes),
                   trajectory_rows_per_modality=sum(ep['steps'] for ep in expected_episodes),
                   bytes=sum(row['bytes'] for row in completed.values()), files=len(completed),
                   checksum='SHA-256 read back from NAS', manifest_sha256=sha(TARGET / manifest_path),
                   verified_at=datetime.now(timezone.utc).isoformat())
    write(REPORT / 'UPLOAD_VERIFICATION.json', summary)
    place_file(TARGET, Path('UPLOAD_VERIFICATION.json'), REPORT / 'UPLOAD_VERIFICATION.json')
    STAGING.rmdir()
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    run()
