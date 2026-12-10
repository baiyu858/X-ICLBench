"""Independent geometry diagnostic only, never substitutes for cuRobo checks."""
from pathlib import Path
import sys,json,yaml,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'rokae_wuji_stage1/src'))
from rokae_wuji_stage1.contract import source_fk

def check(side):
    cfg=yaml.safe_load((ROOT/f'models/{side}/robot.yml').read_text())['robot_cfg']['kinematics']
    report=json.loads((ROOT/f'models/{side}/model_report.json').read_text())
    values=dict(zip(cfg['cspace']['joint_names'],report['home_arm']))
    values.update({x['name']:x['angle_rad'] for x in report['fixed_hand_joints']})
    transforms=source_fk(side,values);spheres={}
    for link,ss in cfg['collision_spheres'].items():
        s=np.array([x['center']+[x['radius']] for x in ss]);t=transforms[link];s[:,:3]=s[:,:3]@t[:3,:3].T+t[:3,3];spheres[link]=s
    rows=[]
    for i,a in enumerate(spheres):
        for b in list(spheres)[i+1:]:
            if b in cfg['self_collision_ignore'].get(a,[]) or a in cfg['self_collision_ignore'].get(b,[]):continue
            sa,sb=spheres[a],spheres[b]
            gap=np.min(np.linalg.norm(sa[:,None,:3]-sb[None,:,:3],axis=-1)-sa[:,None,3]-sb[None,:,3])
            rows.append({'links':[a,b],'minimum_sphere_clearance_m':float(gap)})
    return {'side':side,'spheres':sum(map(len,spheres.values())),'closest_nonexcluded_pairs':sorted(rows,key=lambda r:r['minimum_sphere_clearance_m'])[:8]}
if __name__=='__main__':print(json.dumps([check(s) for s in ('left','right')],indent=2))
