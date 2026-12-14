"""Independent measured-pose verification of the complete released nesting window."""
import json
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import icl062_tolerances as T


def validate_physics(directory):
    p=Path(directory)
    result=json.loads((p/'result.json').read_text())
    if result.get('threshold_policy')!=T.as_dict():
        raise ValueError('Result does not match the active frozen V9 tolerance policy')
    common=yaml.safe_load((p/'franka_config_used.yml').read_text())
    frames=[json.loads(line) for line in (p/'action_trace.jsonl').read_text().splitlines()]
    rows=[r for r in frames if r['phase']=='verify_stability']
    order=result['answer']['order_bottom_to_top']
    checks={'complete_window':len(rows)>=2 and rows[-1]['timestamp_s']-rows[0]['timestamp_s']>=1.-1e-6,
            'physical_lifts':len(result.get('stack_steps',[]))==2 and all(s['lift_m']>=T.MIN_LIFT_M for s in result.get('stack_steps',[])),
            'aligned':False,'nested':False,'upright':False,'supported':False,
            'stationary':False,'released':False,'home':False}
    metrics={}
    if len(rows)>=2:
        positions=np.array([[r['objects'][k]['position_m'] for k in order] for r in rows])
        quaternions=np.array([[r['objects'][k]['quaternion_wxyz'] for k in order] for r in rows])
        times=np.array([r['timestamp_s'] for r in rows]);dt=np.diff(times)
        if np.any(dt<=0):raise ValueError('Non-increasing measured timeline')
        rotations=Rotation.from_quat(quaternions.reshape(-1,4)[:,[1,2,3,0]])
        matrices=rotations.as_matrix().reshape(len(rows),3,3,3)
        speed=np.linalg.norm(np.diff(positions,axis=0),axis=2)/dt[:,None]
        angular=[]
        for i in range(3):
            r=Rotation.from_quat(quaternions[:,i][:,[1,2,3,0]])
            angular.extend(((r[:-1].inv()*r[1:]).magnitude()/dt).tolist())
        xy=np.linalg.norm(positions[:,:,:2]-positions[:,0:1,:2],axis=2)
        pitch=np.diff(positions[:,:,2],axis=1)
        tabletop=common['table']['center_m'][2]+common['table']['size_m'][2]/2
        support=np.abs(positions[:,0,2]-.030-tabletop)
        drift=np.linalg.norm(positions-positions[0],axis=2)
        home_errors=[]
        for row in rows:
            for i,side in enumerate(('left','right')):
                home_errors.append(np.max(np.abs(np.array(row['both_arm_joint_positions'][i])-common['robot']['arms'][side]['initial_joint_pos'])))
        checks.update(aligned=bool(xy.max()<=T.STACK_XY_M),nested=bool(np.all((pitch>=T.NEST_PITCH_MIN_M)&(pitch<=T.NEST_PITCH_MAX_M))),
            upright=bool(np.all(matrices[:,:,2,2]>np.cos(np.deg2rad(T.UPRIGHT_DEG)))),supported=bool(support.max()<=T.SUPPORT_ERROR_M),
            stationary=bool(speed.max()<=T.LINEAR_SPEED_MPS and max(angular)<=T.ANGULAR_SPEED_RADPS and drift.max()<=T.DRIFT_M),
            released=bool(all(min(min(v) for v in row['both_gripper_positions'])>common['robot']['gripper_open_m']*T.GRIPPER_OPEN_FRACTION for row in rows)),
            home=bool(max(home_errors)<=T.HOME_JOINT_RAD))
        metrics=dict(window_seconds=float(times[-1]-times[0]),max_xy_error_m=float(xy.max()),
            nesting_pitch_range_m=[float(pitch.min()),float(pitch.max())],max_speed_m_s=float(speed.max()),
            max_angular_speed_rad_s=float(max(angular)),max_drift_m=float(drift.max()),max_home_error_rad=float(max(home_errors)))
    report={'threshold_policy':T.as_dict(),'passed':all(checks.values()),'checks':checks,'metrics':metrics,'source':'measured per-frame bowl poses, robot joints and fingers; no synthesized states'}
    (p/'physics_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    report=validate_physics(args.output);print(json.dumps(report,indent=2));raise SystemExit(0 if report['passed'] else 2)
