"""Independent CPU validation for one synchronized ICL002 Franka episode."""
import json
import math
import hashlib
import subprocess
import sys
import yaml
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from franka_config.t32_json import read_metadata, validate_json

VIDEOS=('video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4')
TABLES=('joint','ee_pose','ee_delta','action','depth','camera_pose')


def validate(path, *, require_success=True):
    path=Path(path);aligned=(path/'franka_metadata.json').is_file()
    if aligned:validate_json(path)
    meta=read_metadata(path);result=json.loads((path/'result.json').read_text())
    if require_success:
        assert result.get('accepted') and result.get('robot_task_success') and result.get('independent_task_success'),result.get('status')
    assert meta['dataset_schema_version']=='franka_shared_synchronized_v2'
    assert meta['format']=='project_shared_lerobot_modalities'
    assert (meta['arm_dof_per_side'],meta['finger_dof_per_side'],meta['action_dof_per_side'])==(7,2,9)
    assert meta['control_hz']==250 and abs(meta['physics_dt_s']-.004)<1e-12
    n=int(meta['frames']);assert n>1
    counts={}
    for name in TABLES:
        pf=pq.ParquetFile(path/f'{name}.parquet');counts[name]=pf.metadata.num_rows
        assert counts[name]==n*(5 if name in ('depth','camera_pose') else 1),(name,counts[name],n)
        if name in ('joint','ee_pose','ee_delta','action'):
            expected={'joint':20,'ee_pose':16,'ee_delta':8,'action':20}[name]
            assert len(pf.schema.names)==expected,(name,pf.schema.names)
            schema=pf.schema_arrow
            assert schema.field('frame_idx').type==pa.int64()
            assert schema.field('timestamp').type==pa.float64()
            assert all(schema.field(c).type==pa.float32() for c in pf.schema.names[2:])
            t=pq.read_table(path/f'{name}.parquet',columns=['frame_idx','timestamp'])
            idx=t['frame_idx'].to_numpy();ts=t['timestamp'].to_numpy()
            assert np.array_equal(idx,np.arange(n))
            assert np.all(np.diff(ts)>0)
    camera_names=set(meta['cameras'])
    assert camera_names=={'cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front'}
    for name in ('depth','camera_pose'):
        t=pq.read_table(path/f'{name}.parquet',columns=['frame_idx','cam_name'])
        frames=t['frame_idx'].to_numpy();names=t['cam_name'].to_pylist()
        for i in range(n):assert set(names[i*5:(i+1)*5])==camera_names and np.all(frames[i*5:(i+1)*5]==i)
    for name in VIDEOS:
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=nb_read_frames,width,height','-of','json',str(path/name)]))['streams'][0]
        assert int(info['nb_read_frames'])==n,(name,info['nb_read_frames'],n)
        assert (int(info['width']),int(info['height']))==(640,480)
    stamps=[json.loads(line) for line in (path/'video_frames.jsonl').open()]
    assert len(stamps)==n
    assert [entry['frame_idx'] for entry in stamps]==list(range(n))
    expected_steps=[math.floor(i*250/30+.5) for i in range(n)]
    assert [entry['step'] for entry in stamps]==expected_steps
    assert all(abs(entry['timestamp']-entry['step']*.004)<1e-9 for entry in stamps)
    if aligned:
        diagnostics=[json.loads(line) for line in (path/'extensions/video_frame_diagnostics.jsonl').open()]
        assert len(diagnostics)==n
        assert [entry['frame_idx'] for entry in diagnostics]==list(range(n))
        assert all(entry['absolute_step']==entry['recording_origin_absolute_step']+expected_steps[i]
                   for i,entry in enumerate(diagnostics))
    assert set(np.diff(expected_steps))<=set((8,9))
    expected_timestamps=np.asarray([entry['timestamp'] for entry in stamps])
    for name in ('joint','ee_pose','ee_delta','action'):
        actual=pq.read_table(path/f'{name}.parquet',columns=['timestamp'])['timestamp'].to_numpy()
        assert np.allclose(actual,expected_timestamps,atol=1e-9,rtol=0),name
    camera_times=pq.read_table(path/'camera_pose.parquet',columns=['timestamp'])['timestamp'].to_numpy()
    assert np.allclose(camera_times,np.repeat(expected_timestamps,5),atol=1e-9,rtol=0)
    state_steps=0
    changed_control_steps=0;previous_targets=None
    initial_targets=None;target_excursion={'left':0.,'right':0.}
    with (path/'state.jsonl').open() as f:
        for line in f:
            item=json.loads(line);state_steps+=1
            assert item['step']==state_steps
            assert abs(item['time_s']-state_steps*.004)<1e-9
            assert set(item['arms_target'])=={'left','right'}
            if initial_targets is None:initial_targets=item['arms_target']
            for side in target_excursion:
                target_excursion[side]=max(target_excursion[side],float(np.max(np.abs(np.asarray(item['arms_target'][side])-np.asarray(initial_targets[side])))))
            current_targets=np.asarray(item['arms_target']['left']+item['arms_target']['right'])
            if previous_targets is not None and np.max(np.abs(current_targets-previous_targets))>1e-6:
                changed_control_steps+=1
            previous_targets=current_targets
    assert state_steps>=expected_steps[-1] and state_steps<=expected_steps[-1]+9
    assert changed_control_steps>=100
    episode=json.loads((path/'episode.json').read_text())
    selected=episode['active_arm'];other='left' if selected=='right' else 'right'
    common=yaml.safe_load((path/'franka_config_used.yml').read_text())
    scene=yaml.safe_load((path/'scene_config_used.yml').read_text())
    mug_xy=scene['objects']['mug0']['pos'][:2]
    distances={side:math.hypot(mug_xy[0]-base['base_pos'][0],mug_xy[1]-base['base_pos'][1]) for side,base in common['robot']['arms'].items()}
    nearest=min(distances,key=distances.get)
    assert selected==nearest,f'Executed {selected}, nearest-arm rule requires {nearest}'
    layout=json.loads((path/'layout.json').read_text())
    paired=layout.get('x5_pairing')
    if paired and not paired.get('layout_adapted'):
        source_raw=(path/'source_layout.json').read_bytes()
        metadata_raw=(path/'source_scene_metadata.json').read_bytes()
        assert hashlib.sha256(source_raw).hexdigest()==paired['source_layout_sha256']
        assert hashlib.sha256(metadata_raw).hexdigest()==paired['source_metadata_sha256']
        source_layout=json.loads(source_raw);source_metadata=json.loads(metadata_raw)
        source_objects={'mug0':next(obj for obj in source_layout['Rigid']['mug'] if obj['label']==source_metadata['target_mug']),
                        'cup_holder':source_layout['Geometry']['cup_holder'][0]}
        for name,original in paired['original_objects'].items():
            for key in ('category_idx','pos','quat','scale'):
                assert scene['objects'][name].get(key)==original[key],(name,key,'X5 layout differs')
            for key,source_key in [('category_idx','category_idx'),('pos','default_pos'),('quat','default_ori'),('scale','scale')]:
                assert scene['objects'][name].get(key)==source_objects[name][source_key],(name,key,'Original source layout differs')
            assert result['task_assets'][name]['source_sha256']==original['source_asset_sha256']
            assert result['task_assets'][name]['source_sha256']==source_metadata['asset_verification'][name]['sha256']
        assert result['x5_pairing_validation']['original_layout_verified']
    if 'side' in layout:assert selected==layout['side'],f'Executed {selected}, frozen layout requires {layout["side"]}'
    if 'arm_selection' in layout:assert selected==layout['arm_selection']['selected']
    assert target_excursion[selected]>.05,('Selected arm did not execute',target_excursion)
    assert target_excursion[other]<1e-6,('Inactive arm received motion targets',target_excursion)
    assert not list(path.glob('*.hdf5')) and not list(path.glob('*.h5'))
    report={'passed':True,'frames':n,'video_count':5,'parquet_rows':counts,'schema':'franka_shared_synchronized_v2',
            'control_hz':250,'camera_fps':30,'physics_steps':state_steps,
            'changed_control_steps':changed_control_steps,'nearest_step_timeline':True,
            'executed_arm':selected,'arm_target_excursion_rad_or_m':target_excursion,
            'nearest_arm_verified':True,'base_distances_xy_m':distances,
            'x5_pairing':({'source_episode':paired['source_episode'],'layout_adapted':bool(paired.get('layout_adapted')),'original_layout_verified':not paired.get('layout_adapted')} if paired else None),
            'no_hdf5':True,'task_success':bool(result.get('accepted'))}
    (path/('storage_validation.json' if require_success else 'timing_validation.json')).write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    print(json.dumps(validate(sys.argv[1],require_success='--timing-only' not in sys.argv),indent=2))
