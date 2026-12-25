"""Add an ICL-style episode bundle to a native T04 recording; no simulator needed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml



def write_release_streams(source, report):
    """Complete the standard Parquet and video bundle from the captured observations."""
    from scipy.spatial.transform import Rotation

    poses = pq.read_table(source / 'ee_pose.parquet')
    deltas = pq.read_table(source / 'ee_delta.parquet')
    frames = report['frames']
    if poses.num_rows != frames or deltas.num_rows != frames:
        raise ValueError('Pose counts do not match the recorded frames')
    columns = {name: deltas[name] for name in ('frame_idx', 'timestamp')}
    for name in columns:
        if not poses[name].equals(deltas[name]):
            raise ValueError(f'Pose and delta timelines differ at {name}')
    for side in ('left', 'right'):
        pose = f'{side}_arm_joint_state_ee_pose_absolute'
        delta = f'{side}_arm_joint_state_ee_delta_cartesian'
        quat = np.column_stack([poses[f'{pose}_{i}'].to_numpy() for i in (4, 5, 6, 3)])
        rotations = Rotation.from_quat(quat)
        angular = np.vstack((np.zeros(3), (rotations[1:] * rotations[:-1].inv()).as_rotvec()))
        columns.update({f'{delta}_{i}': deltas[f'{delta}_{i}'] for i in range(3)})
        columns.update({f'{delta}_{i + 3}': angular[:, i].astype(np.float32) for i in range(3)})
    pq.write_table(pa.table(columns), source / 'ee_delta_pose6.parquet', compression='zstd')
    for camera, info in report['camera_videos'].items():
        filename = 'video.mp4' if camera == 'cam_head' else f'video_{camera[4:]}.mp4'
        os.link(source / info['file'], source / filename)
    counts = dict(report['data_validation']['parquet_rows'], ee_delta_pose6=frames)
    modalities = source / 'modalities.json'
    meta = json.loads(modalities.read_text())
    meta.update(parquet_rows=counts, ee_delta_pose6='world XYZ delta in metres and rotation-vector delta in radians')
    modalities.write_text(json.dumps(meta,indent=2)+'\n')
    (source / 'writers_closed.json').write_text(json.dumps({'frames':frames, 'errors':[]})+'\n')
    return dict(passed=True, directory=str(source), observation_frames=frames, parquet_rows=counts)


def export_episode(source, episode_id=0, seed=0, report=None):
    import cv2
    import h5py
    source=Path(source)
    if episode_id < 0 or seed < 0: raise ValueError('episode_id and seed must be nonnegative')
    report=report if report is not None else json.loads((source/'result.json').read_text())
    meta=json.loads((source/'modalities.json').read_text())
    n=meta['frames']
    if n<2:raise ValueError('Need at least two observations')
    stem=f'ICL040_demo_{episode_id:03d}'
    dest=source/stem
    temp=source/(dest.name+'.partial')
    if dest.exists() or temp.exists():raise FileExistsError(f'Bundle already exists: {dest} or {temp}')
    temp.mkdir()
    def table(name):
        d=pq.read_table(source/(name+'.parquet')).to_pydict()
        if d['frame_idx']!=list(range(n)):raise ValueError(f'{name} frame mismatch')
        return d
    def wide(d,prefix,count):return np.array([d[f'{prefix}_{j}'] for j in range(count)],dtype=np.float32).T
    try:
        joint=table('joint');target=table('action');pose=table('ee_pose');delta=table('ee_delta')
        timestamps=np.asarray(joint['timestamp'],dtype=np.float64)
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps)<=0):raise ValueError('Invalid timestamps')
        for d in (target,pose,delta):
            if not np.array_equal(d['timestamp'],timestamps):raise ValueError('Unsynchronized tables')
        success=(report.get('exit_code')==0 and report.get('independent_task_success') is True
                 and report.get('camera_validation',{}).get('passed') is True
                 and report.get('data_validation',{}).get('passed') is True)
        cfg=yaml.safe_load((source/'scene_config_used.yml').read_text())
        layout=dict(format='franka_icl040_scene_config_v1',scene_config=cfg,
                    replay_status='unverified; rerunning the task replans and is not action replay',
                    official_robodojo_layout_compatible=False)
        for name in ('layout.json','recorded_layout.json'):
            (temp/name).write_text(json.dumps(layout,ensure_ascii=False,indent=2)+'\n')
        generation=dict(seed=seed,episode_id=episode_id,
            seed_scope='batch sampling seed; not a claim of simulator determinism',
            source_recording=str(source.resolve()),layout=cfg['objects'],
            recorded_layout_scope='configured initial layout, not measured settled poses')
        if 'hard_randomization' in cfg:generation['hard_randomization']=cfg['hard_randomization']
        (temp/'layout_generation.json').write_text(json.dumps(generation,indent=2)+'\n')
        strict=report.get('action_contract')=='one_held_joint_target_per_observation_v1'
        trace_path=source/'observation_trace.hdf5'
        if strict and not trace_path.exists():raise ValueError('Strict action contract requires executed control trace')
        trace=h5py.File(trace_path,'r') if trace_path.exists() else None
        cameras=list(meta['cameras']);videos=[]
        physics_dt_s=float(report.get('physics_dt_s',meta.get('physics_dt_s',.004)))
        attrs=dict(task='ICL040_clean_table_and_reset',seed=seed,success=success,frequency=meta['fps'],
            instruction=report.get('instruction','Sort bowls, cups and fruit into their category regions, then return both arms home.'),
            joint_order='left_arm7,left_gripper,right_arm7,right_gripper',
            policy='Franka_measured_DLS_physical_demo',control_mode='scripted_joint_position_targets',
            gripper_mapping='Franka previous finger command / 0.04, clipped to [0,1]; raw measured fingers retained',
            content_version='franka_sorting_icl_content_v1' if strict else 'franka_sorting_icl_content_legacy',
            action_contract=report.get('action_contract','legacy_substep_targets'),
            layout_id=episode_id,layout_source='layout.json',
            layout_sha256=hashlib.sha256(json.dumps(layout,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            action_alignment='first executed target after observation i; full substep sequence retained' if trace else 'legacy sampled targets; causal actions unavailable',
            causal_control_available=trace is not None,
            rgb_encoding='JPEG95 directly from RGB observations' if trace else 'legacy MP4 decoded and JPEG re-encoded',
            rgb_postprocess=json.dumps(report.get('rgb_postprocess',{'mode':'none'}),sort_keys=True),
            layout_mode='franka_icl040_scene_config_v1')
        with h5py.File(temp/(stem+'.hdf5'),'w') as f:
            f.attrs.update(attrs)
            f.attrs['physics_dt_s']=physics_dt_s
            f.create_dataset('timestamps',data=np.arange(n,dtype=np.float64)/meta['fps'])
            f.create_dataset('simulation_timestamps',data=timestamps)
            tick_targets=None
            if trace is not None:
                tick_times=trace['control/time_s'][:];tick_targets=trace['control/targets'][:]
                starts=np.searchsorted(tick_times,timestamps[:-1]+1e-9,side='right')
                ends=np.searchsorted(tick_times,timestamps[1:]+1e-9,side='right')
                if np.any(starts>=ends):raise ValueError('Observation interval has no executed control')
                f.create_dataset('control/substep_times',data=tick_times)
                f.create_dataset('control/substep_targets',data=tick_targets)
                f.create_dataset('control/observation_interval_ranges',data=np.column_stack([starts,ends]))
                varying=[not np.allclose(tick_targets[a:b],tick_targets[a],atol=1e-7,rtol=0) for a,b in zip(starts,ends)]
                if strict:
                    if any(varying):raise ValueError('Action contract violated: multiple targets between observations')
                    observation_ticks=np.floor(np.arange(n)/(meta['fps']*physics_dt_s)+.5).astype(np.int64)
                    if np.any(ends-starts!=np.diff(observation_ticks)) or not np.allclose(np.diff(tick_times),physics_dt_s,atol=1e-8):
                        raise ValueError('Executed physics steps do not cover observation intervals')
                    if not np.allclose(timestamps,observation_ticks*physics_dt_s,atol=1e-8):raise ValueError('Observations do not follow nearest physics tick schedule')
                f.attrs['intervals_with_multiple_targets']=sum(varying)
                attrs['intervals_with_multiple_targets']=sum(varying)
            f.create_dataset('layout/official_json',data=json.dumps(layout),dtype=h5py.string_dtype())
            f['layout/official_json'].attrs['format']='franka_icl040_scene_config_v1; not official RoboDojo layout schema'
            actions=[]
            for side in ('left','right'):
                arms=wide(joint,side+'_arm_joint_states',7);fingers=wide(joint,side+'_ee_joint_states',2)
                f.create_dataset(f'state/{side}_arm_joint_states',data=arms)
                f.create_dataset(f'state/{side}_ee_joint_states',data=np.clip((wide(target,side+'_joint_target',9)[:,7])/.04,0,1))
                f.create_dataset(f'state/{side}_finger_joint_states',data=fingers)
                for key,count,d in [('ee_pose_absolute',7,pose),('ee_delta_cartesian',3,delta)]:
                    name=f'{side}_arm_joint_state_{key}'
                    f.create_dataset('state/'+name,data=wide(d,name,count))
                t=wide(target,side+'_joint_target',9)
                f.create_dataset(f'control/{side}_joint_targets',data=t)
                offset=0 if side=='left' else 9
                causal=tick_targets[starts,offset:offset+9] if tick_targets is not None else t[:-1]
                actions.extend([causal[:,:7],np.clip((causal[:,7:8])/.04,0,1)])
            f.create_dataset('action',data=np.concatenate(actions,axis=1))
            velocity_path=source/'joint_velocity_targets.jsonl'
            if velocity_path.exists():
                velocity_rows=[json.loads(line) for line in velocity_path.read_text().splitlines()]
                if len(velocity_rows)!=n or any(row['frame_idx']!=i for i,row in enumerate(velocity_rows)):
                    raise ValueError('Velocity target frame mismatch')
                if not np.allclose([row['timestamp'] for row in velocity_rows],timestamps,atol=1e-8):
                    raise ValueError('Velocity target timestamp mismatch')
                for side in ('left','right'):
                    values=np.asarray([row['targets_rad_s'][side] for row in velocity_rows],dtype=np.float32)
                    if values.shape!=(n,7) or not np.isfinite(values).all():raise ValueError('Invalid velocity targets')
                    f.create_dataset(f'control/{side}_joint_velocity_targets',data=values)
                f.attrs['joint_velocity_target_alignment']='observed controller target; interval i uses row i+1, matching position action'
            variable=h5py.vlen_dtype(np.dtype('uint8'))
            for camera in cameras:
                info=report['camera_videos'][camera]
                video=source/info['file'];reader=cv2.VideoCapture(str(video))
                colors=f.create_dataset(f'vision/{camera}/colors',(n,),dtype=variable)
                colors.attrs['encoding']='JPEG'
                if trace is not None:
                    reader.release()
                    original=trace[f'vision/{camera}/colors']
                    if len(original)!=n:raise ValueError('Direct RGB frame count mismatch')
                    for j in range(n):colors[j]=original[j]
                    name=f'{stem}_{camera}.mp4'
                    os.link(video,temp/name);videos.append(name)
                    continue
                i=0
                try:
                    while True:
                        ok,frame=reader.read()
                        if not ok:break
                        if i>=n:raise ValueError(f'{camera}: extra video frames')
                        ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,95])
                        if not ok:raise ValueError('JPEG encoding failed')
                        colors[i]=encoded.reshape(-1);i+=1
                finally:reader.release()
                if i!=n:raise ValueError(f'{camera}: video has {i}, expected {n}')
                name=f'{stem}_{camera}.mp4'
                os.link(video,temp/name);videos.append(name)
            depth={c:f.create_dataset(f'vision/{c}/depth_png16mm',(n,),dtype=variable) for c in cameras}
            counts={c:0 for c in cameras}
            for batch in pq.ParquetFile(source/'depth.parquet').iter_batches(batch_size=5):
                for row in batch.to_pylist():
                    c=row['cam_name'];i=row['frame_idx']
                    if c not in counts or i!=counts[c]:raise ValueError('Depth index mismatch')
                    if row['depth_scale_m']!=.001:raise ValueError('Expected millimetre depth')
                    a=np.frombuffer(row['depth_data'],dtype='<u2').reshape(row['depth_height'],row['depth_width'])
                    ok,png=cv2.imencode('.png',a)
                    if not ok:raise ValueError('Depth encoding failed')
                    depth[c][i]=png.reshape(-1);counts[c]+=1
            if any(v!=n for v in counts.values()):raise ValueError('Missing depth frames')
            for d in depth.values():d.attrs.update(encoding='PNG uint16',scale_m=.001)
        for name in ('ee_pose.parquet','ee_delta.parquet','depth.parquet',
                     'camera_pose.parquet','modalities.json','video_frames.jsonl','scene_config_used.yml'):
            os.link(source/name,temp/name)
        if (source/'joint_velocity_targets.jsonl').exists():
            os.link(source/'joint_velocity_targets.jsonl',temp/'joint_velocity_targets.jsonl')
        # Standard bundle columns use the same units as HDF5; retain native tables explicitly.
        for name in ('joint','action'):
            os.link(source/(name+'.parquet'),temp/(name+'_raw.parquet'))
        standard_joint={'frame_idx':list(range(n)),'timestamp':timestamps.tolist()}
        for side in ('left','right'):
            for j in range(7):standard_joint[f'{side}_arm_joint_states_{j}']=joint[f'{side}_arm_joint_states_{j}']
            standard_joint[side+'_ee_joint_states']=np.clip((wide(target,side+'_joint_target',9)[:,7])/.04,0,1)
        pq.write_table(pa.table(standard_joint),temp/'joint.parquet',compression='zstd')
        action_array=np.concatenate(actions,axis=1)
        standard_action={'frame_idx':list(range(n-1)),'timestamp':timestamps[:-1].tolist()}
        for j in range(16):standard_action[f'action_{j}']=action_array[:,j]
        pq.write_table(pa.table(standard_action),temp/'action.parquet',compression='zstd')
        (temp/'content_schema.json').write_text(json.dumps(dict(
            version=attrs['content_version'], embodiment='dual_franka', arm_dof=7, normalized_action_width=16,
            standard_gripper='normalized previous control panda_finger_joint1, NOT measured finger position',
            measured_fingers='joint_raw.parquet and HDF5 state/*_finger_joint_states',
            hdf5_timestamps='nominal arange(N)/fps, same convention as ICL003',
            parquet_timestamps='actual simulation seconds, matched to HDF5 simulation_timestamps',
            action='one target held for the entire observation interval' if strict else 'first executed target after observation; substep sequence is authoritative',
            single_action_per_interval=not attrs.get('intervals_with_multiple_targets',1),
            raw_metadata='modalities.json describes original raw tables; this file describes converted tables',
            cameras=cameras),indent=2)+'\n')
        (temp/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        data=dict(attrs,episode_name=stem,observation_frames=n,action_steps=n-1,frequency_hz=meta['fps'],
                  trajectory=stem+'.hdf5',videos=videos,camera_names=cameras,
                  camera_metadata=meta,
                  source_recording=str(source.resolve()))
        (temp/(stem+'.json')).write_text(json.dumps(data,indent=2)+'\n')
        if trace is not None:trace.close()
        temp.rename(dest)
        return dict(passed=True,directory=str(dest),observation_frames=n,action_steps=n-1)
    except Exception:
        if 'trace' in locals() and trace is not None:trace.close()
        shutil.rmtree(temp)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();print(json.dumps(export_episode(a.source,a.episode_id,a.seed),indent=2))
