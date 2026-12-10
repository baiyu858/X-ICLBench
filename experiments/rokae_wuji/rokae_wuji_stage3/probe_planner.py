#!/usr/bin/env python3
import argparse,json,sys,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'rokae_wuji_stage1/src'),str(ROOT.parent/'rokae_wuji_stage2/src')]
from rokae_wuji_stage3.common import reserve,curobo_runtime,save,STAGE2

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    lock,out,resources=reserve(a.gpu,a.output);result={'success':False,'resources':resources,'simulator_started':False};planners=[]
    try:
        shutil.copytree(ROOT/'models/left',out/'models/left');shutil.copytree(ROOT/'models/right',out/'models/right')
        curobo_runtime()
        from curobo.kinematics import Kinematics,KinematicsCfg
        from curobo.types import DeviceCfg
        from rokae_wuji_stage3.fk_validation import validate
        from rokae_wuji_stage3.planner import ROKAEPlanner
        from rokae_wuji_stage3.world import world
        import numpy as np
        models={s:Kinematics(KinematicsCfg.from_robot_yaml_file(str(ROOT/f'models/{s}/robot.yml'),device_cfg=DeviceCfg(device='cuda:0'))) for s in ('left','right')}
        result['fk']=validate(models,out)
        mapping=json.loads((STAGE2/'runs/full_01/joint_mapping.json').read_text())
        frames=json.loads((STAGE2/'runs/full_01/frame_jacobian_validation.json').read_text())
        bases={s:frames[s]['root_pose_xyz_wxyz'] for s in ('left','right')}
        states={s:mapping[s]['home_physics_order_rad'] for s in ('left','right')};names={s:mapping[s]['physics_joint_names'] for s in ('left','right')}
        obstacle={'name':'test_obstacle','pose_world':[3.,3.,.5,1.,0.,0.,0.],'dims':[.1,.04,.16],'source':'probe synthetic static cube, no physical test'}
        outcomes=[]
        for side in ('right','left'):
            planner=ROKAEPlanner(side,bases[side],world(side,states,bases,names,obstacle),out,{'dt':.004});planners.append(planner)
            q=np.array(states[side])[mapping[side]['arm_indices']]
            start=planner.fk(q)[0];goal=start.copy();goal[0]+=.02
            first=planner.plan(q,goal_pose_world=goal,label='x_plus_2cm')
            outcomes.append({'side':side,'goal':'x_plus_2cm','success':first['success'],'failure':first.get('failure_reason')})
            if first['success']:
                last=planner.plan(first['position'][-1],goal_joints=q,label='home')
                outcomes.append({'side':side,'goal':'home','success':last['success'],'failure':last.get('failure_reason')})
            planner.close();planners.pop()
        result['outcomes']=outcomes;result['success']=len(outcomes)==4 and all(x['success'] for x in outcomes)
    except Exception:result['error']=traceback.format_exc();print(result['error'],flush=True)
    finally:
        for p in planners:p.close()
        save(out/'result.json',result)
    print('STAGE3_PROBE_RESULT',result,flush=True)
    return 0 if result['success'] else 1
if __name__=='__main__':raise SystemExit(main())
