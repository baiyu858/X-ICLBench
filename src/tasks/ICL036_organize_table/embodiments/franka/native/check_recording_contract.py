"""CPU-only synthetic contract checks; never evidence of physical task success."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import imageio.v2 as imageio
import h5py
import pyarrow.parquet as pq
import yaml

sys.path.insert(0,'/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo')
from franka_synchronized_parquet import SynchronizedParquet
from franka_observation_trace import ObservationTrace
from export_sorting_episode import export_episode


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    out=p.parse_args().out;out.mkdir(parents=True,exist_ok=False)
    cams={name:(8,6) for name in ('cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front')}
    joints={s:['panda_joint'+str(i) for i in range(1,8)]+['finger1','finger2'] for s in ('left','right')}
    recorder=SynchronizedParquet(out,cams,joints,fps=25,tcp_offset_m=.1034,chunk_frames=2)
    trace=ObservationTrace(out/'observation_trace.hdf5',cams)
    writers={n:imageio.get_writer(str(out/(n+'.mp4')),fps=25,codec='libx264',macro_block_size=1,ffmpeg_params=['-threads','1']) for n in cams}
    video_index=[]
    targets=lambda i:{s:np.r_[np.arange(7)*.1+i*.01,[.02,.02]] for s in joints}
    for i in range(4):
        robots={s:dict(joint=np.arange(7)*.1+i*.001,fingers=np.array([.02,.02]),
            ee_pose=np.array([i*.001,0,1,1,0,0,0]),target=targets(max(0,i-1))[s]) for s in joints}
        if i==0:
            wrong={s:dict(v) for s,v in robots.items()};wrong['left']['joint']=np.zeros(6)
            try:recorder.append(0,wrong,{c:np.ones((6,8)) for c in cams},{c:np.eye(4) for c in cams})
            except ValueError:pass
            else:raise AssertionError('Seventh-joint truncation accepted')
            assert recorder.frames==0
        recorder.append(i*.04,robots,{c:np.ones((6,8))*.5 for c in cams},{c:np.eye(4) for c in cams})
        rgb={c:np.full((6,8,3),60+i*30,np.uint8) for c in cams};trace.observation(rgb)
        for c,w in writers.items():w.append_data(rgb[c])
        video_index.append(json.dumps(dict(frame_idx=i,timestamp=i*.04)))
        if i<3:
            for k in range(1,11):trace.control(i*.04+k*.004,targets(i))
    trace.close()
    for w in writers.values():w.close()
    data=recorder.close(4)
    (out/'video_frames.jsonl').write_text('\n'.join(video_index)+'\n')
    (out/'scene_config_used.yml').write_text(yaml.safe_dump(dict(objects=[],robots='dual_franka')))
    report=dict(exit_code=1,independent_task_success=False,instruction='synthetic contract check only',
        action_contract='one_held_joint_target_per_observation_v1',camera_validation=dict(passed=True),
        data_validation=data,camera_videos={c:dict(file=c+'.mp4',frames=4) for c in cams})
    bundle=Path(export_episode(out,0,36,report)['directory'])
    with h5py.File(bundle/'ICL036_demo_000.hdf5','r') as f:
        assert f['action'].shape==(3,16)
        assert f['control/substep_targets'].shape==(30,18)
        assert f['state/left_arm_joint_states'].shape==(4,7)
        assert np.isclose(f['state/left_arm_joint_states'][0,6],.6)
        assert not f.attrs['success'],'Failed physical task mislabeled as successful'
        assert np.allclose(f['action'][:,6],[.6,.61,.62])
        assert np.allclose(f['action'][:,7],.5),'Franka gripper normalization incorrect'
        assert f['vision/cam_head/depth_png16mm'].shape==(4,)
    assert pq.read_table(bundle/'action.parquet').num_columns==18
    # A changed command midway through an interval must be rejected.
    with h5py.File(out/'observation_trace.hdf5','a') as f:f['control/targets'][4,0]=9
    try:export_episode(out,1,36,report)
    except ValueError as exc:assert 'multiple targets' in str(exc)
    else:raise AssertionError('Variable substep targets accepted under strict action contract')
    assert not (out/'ICL036_demo_001.partial').exists()
    print('PASS: seven joints retained; five synchronized cameras; 18 raw/16 normalized controls; millimetre depth; failed-task flag preserved; noncausal action trace rejected.')


if __name__=='__main__':main()
