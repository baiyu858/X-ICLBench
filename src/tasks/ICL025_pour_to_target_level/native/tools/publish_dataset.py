"""Publish the audited ICL025 dataset using the shared NAS episode layout."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from pyarrow.parquet import ParquetFile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/nas_upload'
TARGET = Path('/nas/ouziyi/datasets/sim/ICL025_pour_to_target_level')
MOUNT = Path('/nas')
SHARED_ASSETS = Path('/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/shared_runtime/assets/distractors')
HDR = 'brown_photostudio_02_4k.hdr'
PROFILES = ('clean', 'hard')
SESSIONS = tuple(f'session_{i:03d}' for i in range(75))
VIDEOS = {
    'cam_head': 'video.mp4', 'cam_left_wrist': 'video_left_wrist.mp4',
    'cam_right_wrist': 'video_right_wrist.mp4', 'cam_left_front': 'video_left_front.mp4',
    'cam_right_front': 'video_right_front.mp4',
}
TRACKS = {'joint.parquet': 8, 'ee_pose.parquet': 7, 'ee_delta.parquet': 6}
CORE = {*VIDEOS.values(), *TRACKS, 'depth.parquet', 'episode.json', 'source_layout.json',
        'seed.json', 'trajectory.jsonl', 'video_frames.jsonl'}
HARD = {'hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json', 'hard_render_quality.json'}
ASSET_REF = re.compile(r'@([^@\r\n]+)@')


def read(path):
    return json.loads(path.read_text())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def digest(source):
    if isinstance(source, bytes):
        return {'bytes': len(source), 'sha256': hashlib.sha256(source).hexdigest()}
    if not source.is_file() or source.is_symlink():
        raise ValueError(f'Expected a regular source file at {source}')
    with source.open('rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'bytes': size, 'sha256': sha}


def verify_structure(directory, item, *, published):
    ep = read(directory / 'episode.json')
    layout = directory / 'source_layout.json'
    frames = item['frames']
    steps = item['steps']
    if (ep['status'] != 'validated' or ep['profile'] != item['profile']
            or ep['seed'] != item['seed'] or ep['human']['session_id'] != item['session']
            or ep['human']['preview_video_id'] != item['human_preview_id']
            or ep['steps_completed'] + 1 != steps
            or digest(layout)['sha256'] != ep['source_layout_sha256']
            or ep['source_layout_sha256'] != item['source_layout_sha256']
            or read(layout) != ep['layout']
            or read(directory / 'seed.json') != {'seed': item['seed'], 'profile': item['profile']}):
        raise ValueError(f'Episode provenance mismatch at {directory}')
    if (ep['dataset_validation']['passed'] is not True
            or {name: meta['file'] for name, meta in ep['camera_videos'].items()} != VIDEOS
            or any(meta['frames'] != frames for meta in ep['camera_videos'].values())
            or {p.name for p in directory.glob('*.mp4')} != set(VIDEOS.values())):
        raise ValueError(f'Incorrect five-camera inventory at {directory}')
    depth = ParquetFile(directory / 'depth.parquet')
    fields = {'frame_idx', 'cam_name', 'depth_width', 'depth_height', 'depth_data',
              'depth_dtype', 'depth_scale_m', 'aligned_depth_to_color'}
    if depth.metadata.num_rows != 5 * frames or not fields <= set(depth.schema_arrow.names):
        raise ValueError(f'Depth schema or row count mismatch at {directory}')
    for filename, width in TRACKS.items():
        table = ParquetFile(directory / filename)
        columns = {'frame_idx', 'timestamp'} | {f'{side}_{i}' for side in ('left', 'right') for i in range(width)}
        if table.metadata.num_rows != steps or set(table.schema_arrow.names) != columns:
            raise ValueError(f'Incorrect trajectory schema or row count at {directory / filename}')
    if published and (directory / 'layout.json').read_bytes() != layout.read_bytes():
        raise ValueError(f'Published layout sidecar differs from the audited layout at {directory}')
    if item['profile'] == 'hard':
        plan = read(directory / 'hard_scene.json')
        if (plan['status'] != 'applied' or plan['seed'] != item['seed']
                or plan['plan_sha256'] != ep['hard_plan_sha256']
                or plan['config']['clutter_split'] != item['dataset_split']
                or plan['table']['kind'] != 'solid' or not 9 <= len(plan['distractors']) <= 11
                or digest(directory / plan['overrides_file'])['sha256'] != plan['overrides_sha256']
                or digest(directory / plan['catalog']['snapshot_file'])['sha256'] != plan['catalog']['sha256']):
            raise ValueError(f'Hard scene does not match the audited configuration at {directory}')
        if published:
            portable = (directory / 'hard_scene_replay.usda').read_text()
            for name in ASSET_REF.findall(portable):
                dataset = directory.parents[1]
                asset = Path(os.path.normpath(directory / name))
                if (Path(name).is_absolute() or not asset.is_relative_to(dataset / 'assets')
                        or not (asset.is_file() or (TARGET / asset.relative_to(dataset)).is_file())):
                    raise ValueError(f'Unresolved portable Hard scene asset at {asset}')
        return plan


def delivery_plan():
    sources = {}
    index = []
    assets = {}

    def add(name, source, expected=None):
        name = Path(name)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError(f'Unsafe publication path {name}')
        prior = sources.setdefault(name, (source, expected))
        if prior != (source, expected):
            raise ValueError(f'Conflicting publication sources for {name}')

    for profile in PROFILES:
        collection = ROOT / f'{profile}_collection'
        report = ((ROOT / 'reports') if profile == 'clean' else collection) / 'recorded_payload_recheck.json'
        audit = read(report)
        rows = {row['session_id']: row for row in audit['episodes']}
        origin = collection / 'episodes'
        if (audit['passed'] is not True or audit['accepted'] != 75 or len(audit['episodes']) != 75
                or set(rows) != set(SESSIONS) or {p.name for p in origin.iterdir()} != set(SESSIONS)
                or len({row['preview_video_id'] for row in rows.values()}) != 75):
            raise ValueError(f'Incomplete local {profile} audit or inventory')
        add(f'validation/{profile}_payload_audit.json', report)
        add(f'validation/{profile}_delivery_audit.json', collection / 'delivery_audit.json')
        for i, session in enumerate(SESSIONS):
            directory = origin / session
            base = Path(profile) / session
            row = rows[session]
            if row['verified'] is not True:
                raise ValueError(f'Local episode did not pass the payload audit at {directory}')
            item = {'path': base.as_posix(), 'profile': profile, 'session': session, 'episode_index': i,
                    'seed': row['seed'], 'human_preview_id': row['preview_video_id'],
                    'frames': row['frames_per_camera'], 'steps': row['rows_per_trajectory'],
                    'source_layout_sha256': row['source_layout_sha256']}
            if profile == 'hard':
                item['dataset_split'] = 'train' if i < 50 else 'eval'
            plan = verify_structure(directory, item, published=False)
            for filename in CORE | (HARD if profile == 'hard' else set()):
                add(base / filename, directory / filename)
            add(base / 'layout.json', directory / 'source_layout.json')
            if plan:
                for placement in plan['distractors']:
                    asset = placement['asset']
                    assets[asset['resolved_path']] = asset
            index.append(item)
    if len({item['human_preview_id'] for item in index}) != 150:
        raise ValueError('Clean and Hard video provenance must identify 150 unique references')

    path_map = {}
    for original, asset in assets.items():
        path = Path(original)
        relative = Path('assets/distractors') / path.relative_to(SHARED_ASSETS)
        add(relative, path, asset['sha256'])
        path_map[original] = relative.as_posix()
        for name, checksum in asset.get('dependencies', {}).items():
            dep = Path(asset['catalog_directory']) / name
            add(Path('assets/distractors') / dep.relative_to(SHARED_ASSETS), dep, checksum)
    hdr_dest = Path('assets/Background') / HDR
    add(hdr_dest, ROOT / 'cache/official_native_assets/Background' / HDR)
    path_map[f'/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/Background/{HDR}'] = hdr_dest.as_posix()
    for name, checksum in read(ROOT / 'assets/manifest.json').items():
        add(name, ROOT / name, checksum)
        if name.endswith('/object.usd'):
            metadata = Path(name).with_name('metadata.json')
            add(metadata, ROOT / metadata)
    add('assets/manifest.json', ROOT / 'assets/manifest.json')
    add('ASSET_PATH_MAP.json', json_bytes(path_map))
    add('validation/hard_batch_plan.json', ROOT / 'hard_collection/batch_plan.json')
    add('README.md', REPORT / 'README.md')
    for item in index:
        if item['profile'] != 'hard':
            continue
        base = Path(item['path'])
        raw = sources[base / 'hard_scene_overrides.usda'][0].read_text()
        portable = ASSET_REF.sub(lambda match: '@' + os.path.relpath(path_map[match.group(1)], base) + '@', raw)
        add(base / 'hard_scene_replay.usda', portable.encode())
    add('DATASET_INDEX.jsonl', ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in index).encode())
    return dict(sorted(sources.items())), index


def stage_file(destination, source, expected):
    if destination.is_symlink():
        raise ValueError(f'Unexpected symbolic link at {destination}')
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f'An existing NAS file differs from the verified source at {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name('.' + destination.name + '.icl025.partial')
    if partial.is_symlink():
        raise ValueError(f'Unexpected symbolic link at {partial}')
    with partial.open('wb') as stream:
        if isinstance(source, bytes):
            stream.write(source)
        else:
            with source.open('rb') as incoming:
                shutil.copyfileobj(incoming, stream, 2**20)
        stream.flush()
        os.fsync(stream.fileno())
    if digest(partial) != expected:
        raise ValueError(f'NAS readback checksum mismatch at {destination}')
    partial.rename(destination)


def save_report(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def run(prepare_only, workers):
    sources, index = delivery_plan()

    def hash_source(entry):
        name, (source, checksum) = entry
        result = digest(source)
        if not result['bytes'] and checksum != result['sha256']:
            raise ValueError(f'Empty file at {source}')
        if checksum is not None and result['sha256'] != checksum:
            raise ValueError(f'Local asset checksum mismatch at {source}')
        return name.as_posix(), result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        manifest = dict(pool.map(hash_source, sources.items()))
    counts = dict(Counter(item['profile'] for item in index))
    manifest_bytes = json_bytes({'task_id': 'ICL025', 'profiles': counts, 'files': manifest})
    save_report(REPORT / 'SHA256_MANIFEST.json', manifest_bytes)
    save_report(REPORT / 'DATASET_INDEX.jsonl', sources[Path('DATASET_INDEX.jsonl')][0])
    print(f'Local preflight passed: {counts}, {len(manifest)} files, '
          f'{sum(row["bytes"] for row in manifest.values()):,} bytes', flush=True)
    if prepare_only:
        return

    # Refuse an unmounted local /nas fallback.
    if not any(line.split()[1:3] == [str(MOUNT), 'cifs']
               for line in Path('/proc/mounts').read_text().splitlines()):
        raise OSError('Expected the CIFS dataset mount at /nas')
    if not TARGET.parent.is_dir():
        raise OSError(f'Cannot access dataset directory {TARGET.parent}')
    if TARGET.is_symlink():
        raise ValueError(f'Unexpected symbolic link at {TARGET}')
    TARGET.mkdir(exist_ok=True)
    stage = TARGET / '.incoming_icl025'
    if stage.is_symlink():
        raise ValueError(f'Unexpected symbolic link at {stage}')
    stage.mkdir(exist_ok=True)
    published = {part for part in {p.parts[0] for p in sources} if (TARGET / part).exists()}

    def copy(entry):
        name, (source, _) = entry
        committed = name.parts[0] in published
        destination = (TARGET if committed else stage) / name
        if committed and not destination.is_file():
            raise ValueError(f'Existing published entry has unexpected contents at {destination}')
        stage_file(destination, source, manifest[name.as_posix()])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(copy, sources.items()), start=1):
            if i % 250 == 0 or i == len(sources):
                print(f'NAS SHA-256 readback verified {i}/{len(sources)} files', flush=True)
    for profile in PROFILES:
        base = (TARGET if profile in published else stage) / profile
        if {p.name for p in base.iterdir()} != set(SESSIONS):
            raise ValueError(f'Unexpected episode inventory at {base}')
    for item in index:
        base = TARGET if item['profile'] in published else stage
        verify_structure(base / item['path'], item, published=True)
    paths = sorted({p.parts[0] for p in sources} - published, key=lambda p: (p in PROFILES, p))
    for part in paths:
        (stage / part).rename(TARGET / part)
    stage_file(TARGET / 'SHA256_MANIFEST.json', manifest_bytes, digest(manifest_bytes))
    verification = {
        'passed': True, 'path': str(TARGET), 'profiles': counts,
        'files_readback_verified': len(manifest), 'checksum': 'SHA-256',
        'mp4_files': sum(name.endswith('.mp4') for name in manifest),
        'parquet_files': sum(name.endswith('.parquet') for name in manifest),
        'verified_at': datetime.now(timezone.utc).isoformat(),
    }
    verification_path = TARGET / 'UPLOAD_VERIFICATION.json'
    data = json_bytes(verification)
    if verification_path.exists():
        previous = read(verification_path)
        if any(previous.get(k) != v for k, v in verification.items() if k != 'verified_at'):
            raise ValueError('The existing NAS verification report describes a different release')
        data = verification_path.read_bytes()
    stage_file(verification_path, data, digest(data))
    save_report(REPORT / 'UPLOAD_VERIFICATION.json', data)
    if not any(stage.iterdir()):
        stage.rmdir()
    print(data.decode(), end='', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Choose one to eight file workers')
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.prepare_only, args.workers)
