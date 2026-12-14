"""CPU Pinocchio endpoint IK screen for frozen ICL002 scenes; not collision/PhysX proof."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parents[1]),'/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/task_packages/T02_hanging_mug/tools']
from franka_config import load_config
from t02_planning import catalog,world_hooks


def rot(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()


def goals(scene,common,geom):
    mug=scene['objects']['mug0'];rack=scene['objects']['cup_holder'];p0=np.array(mug['pos']);r0=rot(mug['quat'])
    profile=min(geom['mugs']['2']['rim_grasps'],key=lambda p:abs(p['angle_rad']-math.pi))
    gp=p0+r0@np.array(profile['grasp_local_m']);angle=profile['angle_rad']
    jaw=r0@np.array([math.cos(angle),math.sin(angle),0]);down=np.array([0,0,-1.])
    tool=np.column_stack((np.cross(jaw,down),jaw,down));tcp=common['robot']['tcp_offset_m']
    hand=gp-tool[:,2]*tcp;relp=tool.T@(p0-hand);relr=tool.T@r0
    hook=max(world_hooks({'position_m':rack['pos'],'quaternion_wxyz':rack['quat']},geom),key=lambda h:h['position_m'][2])
    axis=np.array(hook['axis']);axis/=np.linalg.norm(axis);vertical=np.array([0.,0.,1.]);up=vertical-axis*np.dot(axis,vertical);up/=np.linalg.norm(up)
    normal=axis.copy();side=scene['collection_plan']['side'];toward=np.array(common['robot']['arms'][side]['base_pos'])-p0
    if np.dot(np.cross(up,normal),toward)<0:normal=-normal
    target_r=np.column_stack((up,normal,np.cross(up,normal)));hole=np.array(geom['mugs']['2']['hole_center_local_m']);hook_p=np.array(hook['position_m'])
    def goal_at(feature):
        desired_p=feature-target_r@hole;desired_hr=target_r@relr.T;desired_hp=desired_p-desired_hr@relp
        return desired_hp,desired_hr
    return {'pregrasp':(gp+vertical*.13-tool[:,2]*tcp,tool),
            'lift_clear':(gp+vertical*.16-tool[:,2]*tcp,tool),
            'hook_approach':goal_at(hook_p+axis*.14+vertical*.06),
            'hook_seat':goal_at(hook_p+axis*.02-up*.004)}


def main():
    out=HERE/'collection_plan_v5_shared_profile';common=load_config();geom=catalog()
    model=pin.buildModelFromUrdf('/data0/ouziyi/workspace/RoboDojo/Assets/Robots/franka/panda.urdf')
    data=model.createData();frame=model.getFrameId('panda_hand');lower=model.lowerPositionLimit[:7]+.002;upper=model.upperPositionLimit[:7]-.002
    rows=list(csv.DictReader((out/'layout50.csv').open()))
    failed=[]
    for row in rows:
        scene=yaml.safe_load(Path(row['scene']).read_text());side=row['side'];base=common['robot']['arms'][side]
        bp=np.array(base['base_pos']);br=rot(base['base_quat_wxyz']);seed=np.array(base['initial_joint_pos'])
        results={}
        for name,(position,rotation) in goals(scene,common,geom).items():
            target=pin.SE3(br.T@rotation,br.T@(position-bp))
            def residual(q):
                pin.forwardKinematics(model,data,np.r_[q,.04,.04]);pin.updateFramePlacements(model,data)
                error=pin.log6(data.oMf[frame].inverse()*target).vector
                return np.r_[error[:3]*5,error[3:]]
            best=None
            # The Panda has several IK branches. A single home-seeded local solve
            # can report a false unreachable result near the rack.
            rng=np.random.default_rng(1107+int(row['episode_id'])+1000*(row['split']=='hard')+10000*(side=='right'))
            candidates=[seed,np.array(base['initial_joint_pos'])]
            if name.startswith('hook_'):
                candidates += [rng.uniform(lower,upper) for _ in range(18)]
            for candidate in candidates:
                sol=least_squares(residual,np.clip(candidate,lower,upper),bounds=(lower,upper),max_nfev=100,ftol=1e-4,xtol=1e-4,gtol=1e-4)
                e=residual(sol.x);pe=float(np.linalg.norm(e[:3])/5);ae=float(np.linalg.norm(e[3:]))
                if best is None or pe+ae/5<best[0]+best[1]/5:best=(pe,ae,sol.x)
                if pe<.008 and ae<.08:break
            pe,ae,seed=best
            results[name]={'position_error_m':pe,'angle_error_rad':ae,'passed':pe<.008 and ae<.08}
        checks_path=Path(row['scene']).with_name('checks.json');checks=json.loads(checks_path.read_text())
        checks['endpoint_ik']=results;checks['endpoint_ik_passed']=all(r['passed'] for r in results.values())
        checks_path.write_text(json.dumps(checks,indent=2)+'\n')
        row['ik_check']='passed' if checks['endpoint_ik_passed'] else 'failed'
        if not checks['endpoint_ik_passed']:failed.append((row['split'],row['episode_id'],side,results))
    with (out/'layout50.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    plan=json.loads((out/'plan.json').read_text());plan['rows']=rows;plan['endpoint_ik_passed']=len(rows)-len(failed)
    plan['status']='designed_static_and_endpoint_ik_checked_physics_pending' if not failed else 'endpoint_ik_failures_need_resampling'
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'passed':len(rows)-len(failed),'total':len(rows),'failed':[(s,i,side) for s,i,side,_ in failed]},indent=2))


if __name__=='__main__':main()
