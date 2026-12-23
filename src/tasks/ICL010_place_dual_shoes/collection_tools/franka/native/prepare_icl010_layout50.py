"""Freeze the shared configuration and generate 25 clean + 25 hard proposals."""
import argparse, copy, csv, hashlib, json, math, random, sys
from collections import Counter
from pathlib import Path
import numpy as np
import transforms3d as t3d
import yaml

ROOT=Path('/data0/kangning/workspace/franka_validation_kn')
TASK=ROOT/'native_tasks/icl010'
SOURCE=ROOT/'native_tasks/out/ICL053_coffee_near_cabinet_plan/plan.json'
STYLES=['red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def visible_box(sc,center,dims):
    from itertools import product
    c=sc['cameras']['head']['presets'][0];rot=t3d.quaternions.quat2mat(c['quat_wxyz']);w,h=c['resolution']
    for sign in product([-1,1],repeat=3):
        v=rot.T@(np.asarray(center)+np.asarray(sign)*np.asarray(dims)/2-c['pos'])
        if v[2]>=-.05:return False
        u=w/2+w*c['focal_length_mm']/c['horizontal_aperture_mm']*v[0]/-v[2]
        y=h/2-h*c['focal_length_mm']/c['vertical_aperture_mm']*v[1]/-v[2]
        if not (8<u<w-8 and 8<y<h-8):return False
    return True

class ReachCheck:
    def __init__(self,scene,common,bullet_path):
        sys.path.insert(0,str(bullet_path))
        import pybullet as p,pybullet_data
        self.p=p;self.scene=scene;self.common=common;self.robots={}
        p.connect(p.DIRECT);p.setAdditionalSearchPath(pybullet_data.getDataPath())
        shape=p.createCollisionShape(p.GEOM_BOX,halfExtents=(np.array(scene['table']['size'])/2).tolist())
        self.table=p.createMultiBody(0,shape,basePosition=scene['table']['center'])
        for side,base in common['robot']['arms'].items():
            q=base['base_quat_wxyz']
            self.robots[side]=p.loadURDF('franka_panda/panda.urdf',basePosition=base['base_pos'],baseOrientation=q[1:]+q[:1],useFixedBase=True)
    def check(self,objects):
        p=self.p;worst=[0.,0.];margin=float('inf');top=sum([self.scene['table']['center'][2],self.scene['table']['size'][2]/2])
        for side,spec in objects.items():
            rid=self.robots[side]
            for j,q in enumerate(self.common['robot']['initial_joint_pos']):p.resetJointState(rid,j,q)
            h=.0312+.0968-self.common['robot']['tcp_offset_m']
            for center,deg,z in [(spec['pos'],spec['yaw_deg'],z) for z in [.25,h,h+.06,.17]]+[(spec['target_position'],spec['target_yaw_deg'],z) for z in [.18,h+.012,.20]]:
                yaw=math.radians(deg);rot=t3d.euler.euler2mat(math.pi,0,yaw)
                tcp=np.r_[np.array(center[:2])+.105*np.array([math.cos(yaw),math.sin(yaw)]),top+z]
                goal=tcp-rot[:,2]*self.common['robot']['tcp_offset_m']
                sol=p.calculateInverseKinematics(rid,8,goal,p.getQuaternionFromEuler([math.pi,0,yaw]),maxNumIterations=1000,residualThreshold=1e-7)
                for j,q in enumerate(sol[:7]):
                    lo,hi=p.getJointInfo(rid,j)[8:10];margin=min(margin,q-lo,hi-q);p.resetJointState(rid,j,q)
                measured=p.getLinkState(rid,8,computeForwardKinematics=True)
                err=float(np.linalg.norm(np.array(measured[4])-goal));quat=measured[5]
                _,angle=t3d.axangles.mat2axangle(rot@t3d.quaternions.quat2mat([quat[3],*quat[:3]]).T)
                worst=[max(worst[0],err),max(worst[1],abs(float(angle)))]
                p.performCollisionDetection()
                bad=[c for c in p.getContactPoints(rid,self.table) if c[3]>=0 and c[8]<-.001]
                if err>.005 or abs(angle)>.03 or margin<.08 or bad:return None
        return dict(ik_checked=True,ik_model='pybullet_franka_panda_surrogate',max_position_error_m=worst[0],max_angle_error_rad=worst[1],min_joint_limit_margin_rad=margin,static_table_checked=True,motion_planning_checked=False,physx_checked=False,rendering_checked=False)

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=101030)
    ap.add_argument('--bullet-path',type=Path,required=True);a=ap.parse_args()
    sys.path.insert(0,str(ROOT));from franka_config import load_config,apply_scene_config
    common=load_config();scene=apply_scene_config(yaml.safe_load((TASK/'scene_icl010.yml').read_text()),common)
    assert common['cameras']['fps']==30 and abs(common['physics']['dt_s']-1/300)<1e-12
    for spec in scene['objects'].values():spec['usd']=str((TASK/spec['usd']).resolve())
    source=json.loads(SOURCE.read_text());inventory={};lights={}
    for row in source:
        light=row['lighting']
        if light.get('color_name') in ('red','green','blue'):lights.setdefault(light['color_name'],copy.deepcopy(light))
        for obj in row['objects']:
            if obj.get('category','').startswith('icl053_clutter_'):inventory.setdefault(obj['name'],copy.deepcopy(obj))
    assert set(lights)=={'red','green','blue'} and len(inventory)==6
    for obj in inventory.values():assert Path(obj['usd']).is_file(),obj['usd']
    rng=random.Random(a.seed);combos=[(s,c) for s in range(6) for c in range(3)]
    extras_s=[0,0,1,2,3,4,5];extras_c=[0,0,0,1,1,2,2]
    while True:
        rng.shuffle(extras_c)
        if extras_c[0]!=extras_c[1]:break
    combos+=list(zip(extras_s,extras_c));rng.shuffle(combos)
    reach=ReachCheck(scene,common,a.bullet_path);plans=[];top=scene['table']['center'][2]+scene['table']['size'][2]/2
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'configs').mkdir()
    frozen=a.out/'franka_frozen.yml';frozen.write_text(common['_input_yaml']);config_hash=digest(frozen)
    for idx in range(1,51):
        seed=a.seed+idx*1009;r=random.Random(seed);sc=copy.deepcopy(scene)
        for trial in range(1000):
            for side,sign in [('left',-1),('right',1)]:
                spec=sc['objects'][side]
                spec['pos']=[round(sign*r.uniform(.245,.32),4),round(r.uniform(-.215,-.155),4),top+.003]
                spec['target_position']=[round(sign*r.uniform(.245,.32),4),round(r.uniform(-.055,-.03),4),top+.001]
                spec['yaw_deg']=round(r.uniform(92,118) if side=='left' else r.uniform(62,88),2)
                spec['target_yaw_deg']=round(r.uniform(58,82) if side=='left' else r.uniform(98,122),2)
            if any(np.linalg.norm(np.array(s['pos'][:2])-s['target_position'][:2])<.145 for s in sc['objects'].values()):continue
            checked=reach.check(sc['objects'])
            if checked:break
        else:raise RuntimeError('No reachable proposal for '+str(idx))
        hard=idx>25;style='clean';light_name='white';clutter=[]
        if hard:
            s,c=combos[idx-26];style=STYLES[s];light_name=['red','green','blue'][c]
            light=copy.deepcopy(lights[light_name]);light['name']='icl053_'+light_name
            sc['lights']={'active':0,'presets':[light]}
            for name in sorted(r.sample(sorted(inventory),3),key=lambda n:inventory[n]['extents_m'][2],reverse=True):
                obj=copy.deepcopy(inventory[name]);radius=float(obj['radius_xy_m'])
                yaw=round(r.uniform(-180,180),2);theta=math.radians(yaw)
                extent=np.array(obj['extents_m']);xy_extent=np.abs([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])@extent[:2]
                for _ in range(1000):
                    xy=[round(r.uniform(-.55+radius,.55-radius),4),round(r.uniform(.19+radius,.41-radius),4)]
                    box={'center_m':[xy[0],xy[1],top+obj['extents_m'][2]/2],'dims_m':[2*radius+.02,2*radius+.02,obj['extents_m'][2]+.03]}
                    if not visible_box(sc,[xy[0],xy[1],top+extent[2]/2+.004],[*list(xy_extent+.004),extent[2]+.004]):continue
                    if all(np.linalg.norm(np.array(xy)-o['pos_xy_m'])>radius+o['radius_xy_m']+.05 for o in clutter):break
                else:raise RuntimeError('Unable to place rear clutter')
                obj.update(pos_xy_m=xy,yaw_deg=yaw,initial_z_m=float(obj['initial_z_m'])+top-.765)
                # Box covers any yaw, including assets whose local origin is near their bottom.
                obj['planner_box']=box
                clutter.append(obj)
            sc['distractors']=clutter
            sc['hard_randomization']={'table_style':style,'lighting':light,'clutter_names':[o['name'] for o in clutter],'source_plan':str(SOURCE),'source_plan_sha256':digest(SOURCE)}
        sc['collection_plan']={'episode_id':idx,'split':'hard' if hard else 'clean','seed':seed,'common_config_sha256':config_hash,'proposal_only':True,'protected_work_region_xy_m':[[-.7,-.82],[.7,.14]],'clutter_policy':'three distinct ICL053 clutter objects; full XY footprints behind y=0.19; visual bounds inside head frame; planner boxes and runtime clearance guard'}
        cfg=a.out/'configs'/f'episode_{idx:03d}.yml';cfg.write_text(yaml.safe_dump(sc,sort_keys=False))
        entry=dict(episode_id=idx,split='hard' if hard else 'clean',seed=seed,table_style=style,light=light_name,clutter_names=[o['name'] for o in clutter],config=str(cfg.resolve()),config_sha256=digest(cfg),validation=checked,objects=sc['objects'])
        plans.append(entry);print(f'{idx:02d}/50 {entry["split"]} {style} {light_name} IK passed',flush=True)
    reach.p.disconnect()
    counts={'table_styles':dict(Counter(e['table_style'] for e in plans if e['split']=='hard')),'lights':dict(Counter(e['light'] for e in plans if e['split']=='hard')),'clutter':dict(Counter(n for e in plans for n in e['clutter_names']))}
    result={'version':1,'task':'ICL010','seed':a.seed,'franka_config':str(frozen.resolve()),'franka_config_sha256':config_hash,'fps':30,'physics_dt_s':1/300,'balance':counts,'episodes':plans,'validation_scope':'proposals: offline surrogate IK/static table only; native planning, physics and all five recorded cameras must pass at runtime'}
    (a.out/'plan.json').write_text(json.dumps(result,indent=2)+'\n')
    with (a.out/'layout50.csv').open('w') as f:
        keys=['episode_id','split','seed','table_style','light','clutter','left_source','left_target','left_yaws','right_source','right_target','right_yaws','config']
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for e in plans:
            row={k:e[k] for k in keys if k in e};row['clutter']='|'.join(e['clutter_names'])
            for side in ('left','right'):
                o=e['objects'][side];row[side+'_source']=json.dumps(o['pos']);row[side+'_target']=json.dumps(o['target_position']);row[side+'_yaws']=json.dumps([o['yaw_deg'],o['target_yaw_deg']])
            writer.writerow(row)
    print(json.dumps(counts,indent=2))

if __name__=='__main__':main()
