"""Wide, screened shoe layouts with split-local 1..25 IDs and exchanged shoe assets."""
from pathlib import Path
from itertools import product
from collections import Counter
import argparse,copy,csv,hashlib,json,math,random,sys
import numpy as np
import transforms3d as t3d
import yaml

ROOT=Path('/data0/kangning/workspace/franka_validation_kn');TASK=ROOT/'native_tasks/icl010'
sys.path[:0]=[str(ROOT),str(TASK)]
from franka_config import load_config,apply_scene_config
from icl010_asset_paths import resolve_assets
from icl010_collision_audit import forward_kinematics
STYLES=['red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']
SOURCE=ROOT/'native_tasks/out/ICL053_coffee_near_cabinet_plan/plan.json'
SHOE_CORNERS=np.load(TASK/'assets/visibility_hull.npy')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def angular_distance(a,b):return abs((a-b+180)%360-180)
def box_gap(point,center,dims):
    d=np.abs(point-center)-np.asarray(dims)/2
    return float(np.linalg.norm(np.maximum(d,0))+min(float(d.max()),0))
def visible(sc,points,margin=10):
    c=sc['cameras']['head']['presets'][0];rot=t3d.quaternions.quat2mat(c['quat_wxyz']);w,h=c['resolution']
    v=(np.asarray(points)-c['pos'])@rot
    if np.any(v[:,2]>=-.05):return False
    u=w/2+w*c['focal_length_mm']/c['horizontal_aperture_mm']*v[:,0]/-v[:,2]
    y=h/2-h*c['focal_length_mm']/c['vertical_aperture_mm']*v[:,1]/-v[:,2]
    return bool(np.all((u>margin)&(u<w-margin)&(y>margin)&(y<h-margin)))
def oriented_corners(pos,yaw,points=SHOE_CORNERS):return points@t3d.euler.euler2mat(0,0,math.radians(yaw)).T+pos
def layout_visible(sc,objects):
    for obj in objects.values():
        if not visible(sc,oriented_corners(obj['pos'],obj['yaw_deg'])):return False
        goal=np.array(obj['target_position']);corners=np.array(list(product([-.175,.175],[-.08,.08],[.001])))
        if not visible(sc,oriented_corners(goal,obj['target_yaw_deg'],corners)):return False
        # Screen the full shoe bounds at carry height, including intermediate yaw.
        top=sc['table']['center'][2]+sc['table']['size'][2]/2
        for alpha in [0.,.25,.5,.75,1.]:
            xy=(1-alpha)*np.asarray(obj['pos'][:2])+alpha*goal[:2]
            delta=(obj['target_yaw_deg']-obj['yaw_deg']+180)%360-180
            yaw=obj['yaw_deg']+alpha*delta
            if not visible(sc,oriented_corners([*xy,top+.15],yaw)):return False
    return True
def segment_distance(point,a,b):
    a=np.asarray(a);b=np.asarray(b);v=b-a;alpha=np.clip(np.dot(np.asarray(point)-a,v)/np.dot(v,v),0,1)
    return float(np.linalg.norm(np.asarray(point)-(a+alpha*v)))

class ReachCheck:
    def __init__(self,sc,common,bullet_path):
        sys.path.insert(0,str(bullet_path));import pybullet as p,pybullet_data
        self.p=p;self.sc=sc;self.c=common;self.robots={};self.home=common['robot']['initial_joint_pos'];self.top=sc['table']['center'][2]+sc['table']['size'][2]/2
        p.connect(p.DIRECT);p.setAdditionalSearchPath(pybullet_data.getDataPath())
        shape=p.createCollisionShape(p.GEOM_BOX,halfExtents=(np.asarray(sc['table']['size'])/2).tolist());self.table=p.createMultiBody(0,shape,basePosition=sc['table']['center'])
        self.separator={'name':'workspace_midline','planner_box':{'center_m':[0.,-.15,self.top+.7],'dims_m':[.04,2.,1.4]}}
        shape=p.createCollisionShape(p.GEOM_BOX,halfExtents=[.02,1.,.7]);self.wall=p.createMultiBody(0,shape,basePosition=self.separator['planner_box']['center_m'])
        for side,base in common['robot']['arms'].items():
            q=base['base_quat_wxyz'];self.robots[side]=p.loadURDF('franka_panda/panda.urdf',basePosition=base['base_pos'],baseOrientation=q[1:]+q[:1],useFixedBase=True)
            for finger in (9,10):p.resetJointState(self.robots[side],finger,common['robot']['gripper_open_m'])
        assets,_,missing,_=resolve_assets(sc,Path('/data0/ouziyi/workspace/RoboDojo'),None,Path(common['robot']['usd_path']));assert not missing
        self.k=yaml.safe_load((TASK/'franka_curobo_reference.yml').read_text())['robot_cfg']['kinematics'];self.k['urdf_path']=str(assets/'Robots/franka/panda.urdf')
        self.k.setdefault('self_collision_buffer',{}).update(sc['motion'].get('self_collision_buffer_overrides_m',{}))
        self.sphere_names=[];self.centers=[];self.radii=[]
        for link,items in self.k['collision_spheres'].items():
            for item in items:self.sphere_names.append(link);self.centers.append(item['center']);self.radii.append(item['radius'])
        self.centers=np.asarray(self.centers);self.radii=np.asarray(self.radii);ignore=self.k.get('self_collision_ignore',{});self.pairs=[]
        for i,a in enumerate(self.sphere_names):
            for j,b in enumerate(self.sphere_names[i+1:],i+1):
                if a!=b and b not in ignore.get(a,[]) and a not in ignore.get(b,[]):self.pairs.append((i,j))
        self.ia=np.array([a for a,b in self.pairs]);self.ib=np.array([b for a,b in self.pairs])
        padding=self.k.get('self_collision_buffer',{});self.sums=self.radii[self.ia]+self.radii[self.ib]+np.array([padding.get(self.sphere_names[a],0)+padding.get(self.sphere_names[b],0) for a,b in self.pairs])
        self.home_spheres=[]
        for side in self.robots:
            centers,_,_=self.spheres(self.home,side);self.home_spheres.extend(zip(centers,self.radii))
    def spheres(self,q,side):
        values=dict(zip(self.c['robot']['arm_joint_names'],q));values.update({n:self.c['robot']['gripper_open_m'] for n in self.c['robot']['finger_joint_names']})
        fk=forward_kinematics(self.k,values);local=np.array([fk[n][:3,:3]@v+fk[n][:3,3] for n,v in zip(self.sphere_names,self.centers)])
        self_gap=float((np.linalg.norm(local[self.ia]-local[self.ib],axis=1)-self.sums).min())
        base=self.c['robot']['arms'][side];rot=t3d.quaternions.quat2mat(base['base_quat_wxyz']);world=local@rot.T+base['base_pos'];world_gap=min(box_gap(c,np.array(self.sc['table']['center']),self.sc['table']['size'])-r for c,r in zip(world,self.radii))
        wall=self.separator['planner_box'];world_gap=min(world_gap,min(box_gap(c,np.asarray(wall['center_m']),wall['dims_m'])-r for c,r in zip(world,self.radii)))
        return world,self_gap,float(world_gap)
    def initial_clear(self,objects):
        for obj in objects.values():
            R=t3d.euler.euler2mat(0,0,math.radians(obj['yaw_deg']));lo=np.array([-.13,-.050537,0]);hi=np.array([.13,.050537,.133633])
            for center,radius in self.home_spheres:
                local=R.T@(center-obj['pos']);gap=np.linalg.norm(local-np.clip(local,lo,hi))-radius
                if gap<.015:return False
        return True
    def solve(self,rid,side,tcp,yaw,previous):
        p=self.p;rot=t3d.euler.euler2mat(math.pi,0,yaw);goal=np.asarray(tcp)-rot[:,2]*self.c['robot']['tcp_offset_m']
        seeds=[previous,self.home,[-.2,-.7,0.,-2.1,0.,1.6,-2.0],[.2,-.7,0.,-2.1,0.,1.6,0.]]
        for seed in seeds:
            for j,q in enumerate(seed):p.resetJointState(rid,j,q)
            sol=p.calculateInverseKinematics(rid,8,goal,p.getQuaternionFromEuler([math.pi,0,yaw]),maxNumIterations=900,residualThreshold=1e-7);q=[];margin=100.
            for j,value in enumerate(sol[:7]):
                lo,hi=p.getJointInfo(rid,j)[8:10];choices=[value+2*math.pi*k for k in range(-2,3) if lo+.08<value+2*math.pi*k<hi-.08]
                if not choices:break
                value=min(choices,key=lambda v:abs(v-seed[j]));q.append(value);margin=min(margin,value-lo,hi-value)
            if len(q)!=7:continue
            for j,value in enumerate(q):p.resetJointState(rid,j,value)
            state=p.getLinkState(rid,8,computeForwardKinematics=True);err=float(np.linalg.norm(np.asarray(state[4])-goal));quat=state[5]
            _,angle=t3d.axangles.mat2axangle(rot@t3d.quaternions.quat2mat([quat[3],*quat[:3]]).T)
            if err>.005 or abs(angle)>.03:continue
            _,self_gap,world_gap=self.spheres(q,side)
            if self_gap<.002 or world_gap<.001:continue
            p.performCollisionDetection()
            if any(c[3]>=0 and c[8]<-.001 for body in (self.table,self.wall) for c in p.getContactPoints(rid,body)):continue
            return q,[err,abs(float(angle)),margin,self_gap,world_gap]
        return None
    def check(self,objects):
        if not self.initial_clear(objects):return None
        checks=[];h=.0312+.0968-self.c['robot']['tcp_offset_m']
        for side,obj in objects.items():
            previous=self.home
            poses=[(obj['pos'],obj['yaw_deg'],z) for z in [.25,h,h+.06,.17]]+[(obj['target_position'],obj['target_yaw_deg'],z) for z in [.18,h+.012,.20]]
            for pos,deg,z in poses:
                yaw=math.radians(deg);lateral=float(self.sc.get('grasp',{}).get('lateral_offset_m_by_asset',{}).get(obj.get('asset_id',side),0.))
                tcp=[pos[0]+.105*math.cos(yaw)-lateral*math.sin(yaw),pos[1]+.105*math.sin(yaw)+lateral*math.cos(yaw),self.top+z]
                result=self.solve(self.robots[side],side,tcp,yaw,previous)
                if result is None:return None
                previous,values=result;checks.append(values)
        return {'ik_checked':True,'ik_model':'pybullet_franka_surrogate_with_official_planner_sphere_checks','max_position_error_m':max(v[0] for v in checks),'max_angle_error_rad':max(v[1] for v in checks),'min_joint_limit_margin_rad':min(v[2] for v in checks),'min_self_sphere_gap_m':min(v[3] for v in checks),'min_table_separator_sphere_gap_m':min(v[4] for v in checks),'motion_planning_checked':False,'physx_checked':False}

def features(objects):
    values=[]
    for obj in objects.values():
        values.extend(np.array([*obj['pos'][:2],*obj['target_position'][:2]])/np.array([.18,.25,.18,.25]))
        for key in ('yaw_deg','target_yaw_deg'):
            a=math.radians(obj[key]);values.extend([.65*math.cos(a),.65*math.sin(a)])
    return np.array(values)

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--bullet-path',type=Path,required=True);ap.add_argument('--pool',type=int,default=160);ap.add_argument('--seed',type=int,default=111042);a=ap.parse_args()
    common=load_config();sc=apply_scene_config(yaml.safe_load((TASK/'scene_icl010.yml').read_text()),common);top=sc['table']['center'][2]+sc['table']['size'][2]/2
    for side,asset in [('left','right.usda'),('right','left.usda')]:
        sc['objects'][side].update(usd=str((TASK/'assets'/asset).resolve()),asset_id=Path(asset).stem,workspace_side=side)
    reach=ReachCheck(sc,common,a.bullet_path);rng=random.Random(a.seed);pool=[];attempts=0
    while len(pool)<a.pool and attempts<100000:
        attempts+=1;objects=copy.deepcopy(sc['objects'])
        for side,sign in [('left',-1),('right',1)]:
            obj=objects[side];obj['pos']=[sign*rng.uniform(.27,.52),rng.uniform(-.42,-.04),top+.003]
            obj['target_position']=[sign*rng.uniform(.27,.52),rng.uniform(-.25,.06),top+.001]
            obj['yaw_deg']=(rng.choice(range(0,360,45))+rng.uniform(-12,12))%360
            obj['target_yaw_deg']=(rng.choice(range(0,360,45))+rng.uniform(-12,12))%360
            for key in ('pos','target_position'):obj[key]=[round(float(v),4) for v in obj[key]]
            obj['yaw_deg']=round(obj['yaw_deg'],2);obj['target_yaw_deg']=round(obj['target_yaw_deg'],2)
        if any(not .18<=np.linalg.norm(np.array(o['pos'][:2])-o['target_position'][:2])<=.50 or not 40<=angular_distance(o['yaw_deg'],o['target_yaw_deg'])<=170 for o in objects.values()):continue
        if not layout_visible(sc,objects):continue
        checked=reach.check(objects)
        if checked:
            pool.append({'objects':objects,'validation':checked})
            if len(pool)%10==0:print(f'Feasible wide pool {len(pool)}/{a.pool}; samples={attempts}',flush=True)
    if len(pool)<70:raise RuntimeError(f'Only {len(pool)} safe candidates after {attempts} samples; do not start collection')
    vectors=np.array([features(p['objects']) for p in pool]);chosen=[int(np.argmax(np.linalg.norm(vectors,axis=1)))];dist=np.full(len(pool),np.inf)
    while len(chosen)<50:
        dist=np.minimum(dist,np.linalg.norm(vectors-vectors[chosen[-1]],axis=1));dist[chosen]=-1;chosen.append(int(np.argmax(dist)))
    selected=[pool[i] for i in chosen[::2]]+[pool[i] for i in chosen[1::2]]
    source=json.loads(SOURCE.read_text());inventory={};lights={}
    for row in source:
        light=row['lighting']
        if light.get('color_name') in ('red','green','blue'):lights.setdefault(light['color_name'],copy.deepcopy(light))
        for obj in row['objects']:
            if obj.get('category','').startswith('icl053_clutter_'):inventory.setdefault(obj['name'],copy.deepcopy(obj))
    combos=[(s,c) for s in range(6) for c in range(3)]+list(zip([0,0,1,2,3,4,5],[0,1,0,1,2,2,0]));rng.shuffle(combos)
    a.out.mkdir(parents=True,exist_ok=False);frozen=a.out/'franka_frozen.yml';frozen.write_text(common['_input_yaml']);entries=[]
    for global_id,candidate in enumerate(selected,1):
        hard=global_id>25;split='hard' if hard else 'clean';local_id=global_id-25 if hard else global_id;seed=a.seed+global_id*1009;r=random.Random(seed);cfg=copy.deepcopy(sc);cfg['objects']=candidate['objects'];style='clean';color='white';clutter=[]
        cfg['workspace_policy'].pop('source_y_m',None);cfg['workspace_policy'].pop('target_y_m',None)
        cfg['workspace_policy']['reason']='Wide screened source/target poses; common table/robot/camera geometry retained'
        cfg['planner_only_obstacles']=[reach.separator]
        if hard:
            style_index,color_index=combos[local_id-1];style=STYLES[style_index];color=['red','green','blue'][color_index];light=copy.deepcopy(lights[color]);light['name']='icl053_'+color;cfg['lights']={'active':0,'presets':[light]}
            names=sorted(r.sample(sorted(inventory),3),key=lambda n:inventory[n]['extents_m'][2],reverse=True)
            for name in names:
                obj=copy.deepcopy(inventory[name]);radius=obj['radius_xy_m'];yaw=r.uniform(-180,180);R=t3d.euler.euler2mat(0,0,math.radians(yaw));extent=np.array(obj['extents_m']);corners=np.array(list(product([-1,1],repeat=3)))*extent/2
                for _ in range(20000):
                    xy=[r.uniform(-.55,.55),r.uniform(.025,.365)];center=np.array([*xy,top+extent[2]/2+.004]);points=corners@R.T+center
                    if not visible(cfg,points):continue
                    if any(segment_distance(xy,o['pos'][:2],o['target_position'][:2])<.20+radius+.06 for o in cfg['objects'].values()):continue
                    if any(np.linalg.norm(np.asarray(xy)-o['pos_xy_m'])<radius+o['radius_xy_m']+.04 for o in clutter):continue
                    break
                else:raise RuntimeError(f'No safe visible clutter pocket for {split}{local_id}:{name}')
                obj.update(pos_xy_m=[round(v,4) for v in xy],yaw_deg=round(yaw,2),initial_z_m=float(obj['initial_z_m'])+top-.765)
                obj['planner_box']={'center_m':[obj['pos_xy_m'][0],obj['pos_xy_m'][1],float(top+extent[2]/2)],'dims_m':[2*radius+.02,2*radius+.02,float(extent[2]+.03)]};clutter.append(obj)
            cfg['distractors']=clutter;cfg['hard_randomization']={'table_style':style,'lighting':light,'clutter_names':names,'source_plan':str(SOURCE),'source_plan_sha256':digest(SOURCE)}
        cfg['collection_plan']={'version':2,'collection_id':global_id,'episode_id':local_id,'split':split,'seed':seed,'common_config_sha256':digest(frozen),'layout_policy':'wide_position_and_yaw_v2','shoe_assets_swapped':True,'clutter_policy':'visible pockets outside both 20cm-radius source-to-goal swept capsules with additional6cm margin'}
        path=a.out/'configs'/split/f'episode_{local_id:03d}.yml';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(cfg,sort_keys=False))
        entries.append({'collection_id':global_id,'episode_id':local_id,'split':split,'seed':seed,'table_style':style,'light':color,'clutter_names':[o['name'] for o in clutter],'config':str(path.resolve()),'config_sha256':digest(path),'objects':cfg['objects'],'validation':candidate['validation']})
    reach.p.disconnect();stats={}
    for side in ('left','right'):
        stats[side]={}
        for key in ('pos','target_position'):
            points=np.array([e['objects'][side][key] for e in entries]);stats[side][key]={'x_m':[float(points[:,0].min()),float(points[:,0].max())],'y_m':[float(points[:,1].min()),float(points[:,1].max())]}
        stats[side]['goal_yaw_bins_45deg']=dict(Counter(int((e['objects'][side]['target_yaw_deg']+22.5)%360//45)*45 for e in entries))
    plan={'version':2,'task':'ICL010','numbering':'episode_id1..25 independently within each split; collection_id is internal only','franka_config':str(frozen.resolve()),'franka_config_sha256':digest(frozen),'fps':30,'physics_dt_s':1/300,'shoe_assets_swapped':True,'layout_diversity':stats,'pool_feasible':len(pool),'pool_samples':attempts,'balance':{'table_styles':dict(Counter(e['table_style'] for e in entries if e['split']=='hard')),'lights':dict(Counter(e['light'] for e in entries if e['split']=='hard'))},'episodes':entries}
    (a.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with (a.out/'layout50.csv').open('w',newline='') as f:
        keys=['split','episode_id','collection_id','seed','table_style','light','clutter_names','left_source','left_target','left_yaws','right_source','right_target','right_yaws','config'];writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for e in entries:
            row={k:e[k] for k in keys if k in e};row['clutter_names']='|'.join(e['clutter_names'])
            for side in ('left','right'):
                o=e['objects'][side];row[side+'_source']=json.dumps(o['pos']);row[side+'_target']=json.dumps(o['target_position']);row[side+'_yaws']=json.dumps([o['yaw_deg'],o['target_yaw_deg']])
            writer.writerow(row)
    print(json.dumps({'layout_diversity':stats,'balance':plan['balance']},indent=2),flush=True)

if __name__=='__main__':main()
