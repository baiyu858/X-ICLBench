"""Publish a validated ICL061-compatible episode without changing action semantics."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from icl017_storage_schema import SCHEMA_VERSION
from validate_icl017_storage_v2 import validate_storage

DATA_FILES=('joint.parquet','ee_pose.parquet','ee_delta.parquet','ee_delta_pose6.parquet',
            'action.parquet','depth.parquet','camera_pose.parquet','modalities.json',
            'video_frames.jsonl','franka_config_input.yml','franka_config_used.yml',
            'native_config_used.yml','scene_config_used.yml','layout.json')


def write_task_snapshots(source, scene, native_path, report):
    import yaml
    source=Path(source)
    (source/'native_config_used.yml').write_text(Path(native_path).read_text())
    (source/'scene_config_used.yml').write_text(yaml.safe_dump(scene,sort_keys=False))
    layout={'format':'icl017_scene_config_v1','scene_config':scene,
            'recorded_layout_scope':'configured initial scene; measured trajectories remain in state.jsonl',
            'official_robodojo_layout_compatible':False}
    (source/'layout.json').write_text(json.dumps(layout,indent=2)+'\n')
    report['native_config_snapshot_source']=str(native_path)


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError as exc:
        import errno
        if exc.errno not in (errno.EXDEV,errno.EPERM,errno.EOPNOTSUPP,errno.ENOSYS):
            raise
        shutil.copyfile(source,destination)


def export_episode(source, episode_id=0, seed=0, report=None):
    source=Path(source)
    report=report if report is not None else json.loads((source/'result.json').read_text())
    checked=validate_storage(source)
    meta=json.loads((source/'modalities.json').read_text())
    if not report.get('camera_validation',{}).get('passed'):
        raise ValueError('Five-camera video validation is required')
    if not json.loads((source/'validation.json').read_text()).get('passed'):
        raise ValueError('Physical task and storage validation must pass before publication')
    destination=source/f'ICL017_episode_{episode_id:03d}'
    temporary=destination.with_name(destination.name+'.partial')
    if destination.exists() or temporary.exists():
        raise FileExistsError(f'Existing bundle preserved: {destination}')
    temporary.mkdir()
    try:
        for name in DATA_FILES+('result.json','validation.json','storage_validation.json'):
            if not (source/name).is_file():
                raise FileNotFoundError(name)
            link_or_copy(source/name,temporary/name)
        for camera in meta['camera_metadata'].values():
            link_or_copy(source/camera['file'],temporary/camera['file'])
        contract={'version':SCHEMA_VERSION,'task':'ICL017','episode_id':episode_id,'seed':seed,
                  'observation_frames':meta['frames'],'action_rows':meta['frames'],
                  'action_dimension':18,'action':'absolute joint position targets held during sampled step',
                  'finger_joints_per_side':2,'gripper_units':'metres','state_scalar_dtype':'float32',
                  'timestamp':'actual recording physics step * physics_dt_s','fps':meta['fps'],
                  'storage_validation':checked,'created':time.time()}
        (temporary/'content_schema.json').write_text(json.dumps(contract,indent=2)+'\n')
        # Validate the published names and paths as well as the source files.
        validate_storage(temporary)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return {'passed':True,'directory':str(destination),'schema':SCHEMA_VERSION,
            'observation_frames':meta['frames'],'action_rows':meta['frames'],'action_dimension':18}
