"""CPU visual rehearsal of dual-Franka sorting. NOT a physics grasp rollout.

Real Panda URDF + joint-limited IK; object transport is kinematic. No training
data is emitted. Run with the RoboDojo Python and --runtime pointing to the
isolated pybullet install. Scene JSON is the reusable task specification.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from franka_config import load_config, save_snapshot, scene_robots, sorting_table_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runtime', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--seed', type=int, default=36)
parser.add_argument('--fps', type=int, default=None)
parser.add_argument('--franka-config',type=Path,default=None)
parser.add_argument('--still-only', action='store_true')
parser.add_argument('--audit-only', action='store_true', help='Check all IK targets without rendering video')
args = parser.parse_args()
common=load_config(args.franka_config)
if args.fps is None:args.fps=common['cameras']['fps']
sys.path.insert(0, str(args.runtime.resolve()))
import pybullet as p
import pybullet_data
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
save_snapshot(out,common)
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
table_common=sorting_table_config(common,{'width_m':1.32,'depth_m':.90,'surface_z_m':.74})
Z=float(table_common['surface_z_m'])
W,H=common['cameras']['head']['resolution']
FPS = args.fps
rng = np.random.default_rng(args.seed)
font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font = ImageFont.truetype(font_path, 16)
small = ImageFont.truetype(font_path, 12)

def box(half, pos, color):
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    return p.createMultiBody(0, -1, vis, pos)

box([2,2,.015], [0,0,-.025], [.17,.20,.23,1])
box([table_common['width_m']/2,table_common['depth_m']/2,table_common.get('thickness_m',.05)/2],table_common.get('center_m',[0,0,Z-.025]),[.72,.64,.51,1])
for x in (-.55,.55):
    for y in (-.35,.35): box([.035,.035,Z/2], [x,y,Z/2-.025], [.25,.28,.30,1])
zones = {'bowl':[-.43,.22], 'cup':[0,.22], 'fruit':[.43,.22]}
colors = {'bowl':[.38,.67,.78,1], 'cup':[.68,.59,.79,1], 'fruit':[.55,.73,.45,1]}
for name,(x,y) in zones.items(): box([.195,.18,.002], [x,y,Z+.002], colors[name])
box([.64,.002,.001],[0,0,Z+.003],[.92,.91,.85,1])

robots = {}
homes = {}
limits_lo=[-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973]
limits_hi=[2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973]
for arm,spec in common['robot']['arms'].items():
    q=spec['base_quat_wxyz']
    rid=p.loadURDF('franka_panda/panda.urdf',spec['base_pos'],[q[1],q[2],q[3],q[0]],useFixedBase=True)
    homes[arm]=list(common['robot']['initial_joint_pos'])
    for j,value in enumerate(homes[arm]):p.resetJointState(rid,j,value)
    for j in (9,10):p.resetJointState(rid,j,common['robot']['gripper_open_m'])
    robots[arm]=rid

def mesh_body(vertices, faces, color, pos):
    visual=p.createVisualShape(p.GEOM_MESH,vertices=vertices,indices=faces,rgbaColor=color)
    return p.createMultiBody(0,-1,visual,pos)

def vessel(radius,height,color,pos,kind):
    # Closed shell with visible inner surface; no filled-cylinder bowl/cup.
    n=40
    profile=([(0,0),(.026,0),(.047,.042),(.047,.046),(.041,.046),(.022,.008),(0,.008)]
             if kind=='bowl' else [(0,0),(radius,0),(radius,height),(radius-.006,height),(radius-.006,.007),(0,.007)])
    v=[]
    for r,z in profile:
        v.extend([[r*math.cos(i*2*math.pi/n),r*math.sin(i*2*math.pi/n),z] for i in range(n)])
    f=[]
    for k in range(len(profile)-1):
        for i in range(n):
            a=k*n+i;b=k*n+(i+1)%n;c=(k+1)*n+i;d=(k+1)*n+(i+1)%n
            f.extend([a,b,c,b,d,c])
    return mesh_body(v,f,color,pos)

objects=[]
# Stratified randomness: every object starts below the midline, no overlaps.
slots=[[-.37,-.12],[-.13,-.27],[.13,-.13],[.29,-.27],[-.26,-.27],[.34,-.10]]
specs=[('bowl','bowl_ivory',[.94,.92,.85,1]),('cup','cup_teal',[.13,.56,.57,1]),
       ('fruit','apple',[.79,.13,.09,1]),('fruit','orange',[.96,.44,.06,1]),
       ('bowl','bowl_blue',[.23,.43,.65,1]),('cup','cup_cream',[.9,.79,.56,1])]
for i,(kind,name,color) in enumerate(specs):
    xy=(np.array(slots[i])+rng.uniform(-.022,.022,2)).tolist()
    pos=xy+[Z+.006]
    if kind=='fruit':
        radius=.034 if name=='apple' else .032
        vis=p.createVisualShape(p.GEOM_SPHERE,radius=radius,rgbaColor=color)
        pos[2]+=radius
        body=p.createMultiBody(0,-1,vis,pos)
        stem=box([.003,.003,.009],[pos[0],pos[1],pos[2]+radius],[.25,.20,.08,1])
    else:
        body=vessel(.032,.083,color,pos,kind);stem=None
    objects.append(dict(name=name,category=kind,body=body,stem=stem,initial=pos,position=pos.copy(),arm='left' if kind=='bowl' or (kind=='cup' and xy[0]<0) else 'right'))

head=common['cameras']['head']
from scipy.spatial.transform import Rotation
rotation=Rotation.from_quat(np.roll(head['quat_wxyz'],-1)).as_matrix()
eye=np.array(head['pos']);forward=-rotation[:,2];up=rotation[:,1]
view=p.computeViewMatrix(eye,eye+forward,up)
fov=math.degrees(2*math.atan(head['vertical_aperture_mm']/(2*head['focal_length_mm'])))
proj=p.computeProjectionMatrixFOV(fov,W/H,*head['clipping_range_m'])
camera=dict(eye_xyz=head['pos'],vertical_fov_deg=fov,resolution=[W,H])
def screen(pos):
    point=np.array(proj).reshape(4,4,order='F')@np.array(view).reshape(4,4,order='F')@np.r_[pos,1]
    point=point[:3]/point[3]
    return ((point[0]+1)*W/2,(1-point[1])*H/2)

def frame(stage,count):
    pixels=p.getCameraImage(W,H,view,proj,renderer=p.ER_TINY_RENDERER,lightDirection=[-2,-1,4],shadow=1)[2]
    im=Image.fromarray(np.asarray(pixels,dtype=np.uint8).reshape(H,W,4)[:,:,:3])
    d=ImageDraw.Draw(im)
    d.rectangle([0,0,W,70],fill=(26,34,42))
    d.text((22,10),'DUAL FRANKA  /  TABLEWARE & FRUIT SORTING',font=font,fill=(244,246,248))
    d.text((22,39),f'{stage}    |    sorted {count}/6    |    kinematic layout preview',font=small,fill=(190,208,217))
    for kind,xy in zones.items():
        x,y=screen([xy[0],.36,Z+.01]);label={'bowl':'BOWLS','cup':'CUPS','fruit':'FRUIT'}[kind]
        bb=d.textbbox((0,0),label,font=font);tw=bb[2]-bb[0]
        d.rounded_rectangle([x-tw/2-9,y-4,x+tw/2+9,y+25],radius=5,fill=(30,40,45))
        d.text((x-tw/2,y),label,font=font,fill=(246,246,239))
    for side in robots:
        base=common['robot']['arms'][side]['base_pos']
        x,y=screen([base[0],base[1]-.08,Z])
        d.text((x-55,min(y+25,H-26)),side.upper()+' FRANKA',font=small,fill=(242,244,246))
    return np.asarray(im)

initial=frame('Initial pose / unsorted objects',0)
imageio.imwrite(out/'initial.png',initial)
if args.still_only:
    p.disconnect()
    raise SystemExit(0)
writer=None if args.audit_only else imageio.get_writer(out/'sorting_demo.mp4',fps=FPS,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1'])
total=0
def emit(stage,count):
    global total
    if writer is not None: writer.append_data(frame(stage,count))
    total+=1
def hold(stage,count,seconds):
    im=None if writer is None else frame(stage,count)
    global total
    for _ in range(round(FPS*seconds)):
        if writer is not None: writer.append_data(im)
        total+=1

quat=p.getQuaternionFromEuler([math.pi,0,0])
errors=[]
def move(arm,target,stage,count,seconds=.55,carry=None,offset=None,opening=None):
    if opening is None:opening=common['robot']['gripper_open_m']
    rid=robots[arm]
    start=np.array([p.getJointState(rid,j)[0] for j in range(7)])
    goal=np.array(p.calculateInverseKinematics(rid,11,target,quat,
        lowerLimits=limits_lo+[0,0],upperLimits=limits_hi+[.04,.04],
        jointRanges=(np.array(limits_hi)-limits_lo).tolist()+[.04,.04],
        restPoses=start.tolist()+[opening,opening],maxNumIterations=300,residualThreshold=.0001)[:7])
    # Bullet's null-space solver may return a small limit overshoot. Execute
    # only bounded joints and judge the resulting measured TCP, not raw IK.
    goal=np.clip(goal,limits_lo,limits_hi)
    for k in range(1,round(FPS*seconds)+1):
        t=k/round(FPS*seconds);u=t*t*(3-2*t)
        for j,q in enumerate(start+(goal-start)*u): p.resetJointState(rid,j,q)
        for j in (9,10): p.resetJointState(rid,j,opening)
        if carry is not None:
            ee=np.array(p.getLinkState(rid,11,computeForwardKinematics=True)[4])
            xyz=ee+offset
            p.resetBasePositionAndOrientation(carry['body'],xyz,[0,0,0,1]);carry['position']=xyz.tolist()
            if carry['stem'] is not None:
                p.resetBasePositionAndOrientation(carry['stem'],xyz+[0,0,.034],[0,0,0,1])
        emit(stage,count)
    actual=np.array(p.getLinkState(rid,11,computeForwardKinematics=True)[4])
    err=float(np.linalg.norm(actual-target));errors.append(dict(stage=stage,arm=arm,error_m=err))
    if err>.018: raise RuntimeError(f'Unreachable target ({err:.3f} m): {stage} {target}')
    print(f'{stage}: IK error {err*1000:.1f} mm',flush=True)
    return actual

config=dict(task='tableware_fruit_sorting',embodiment='dual_franka',seed=args.seed,
    instruction='Sort all bowls, cups and fruit into their respective regions in the upper half of the table, then return both arms to their initial poses.',
    table=table_common,
    coordinates='X image left/right; +Y toward far/top edge; +Z up',
    source_region=dict(x=[-.60,.60],y=[-.36,-.05]),
    target_regions={k:dict(center_xy=v,half_extent_xy=[.195,.18]) for k,v in zones.items()},
    robots=scene_robots(common), franka_config=common,
    objects=[{k:v for k,v in obj.items() if k in ('name','category','initial','arm')} for obj in objects],
    preview=dict(engine='PyBullet DIRECT TinyRenderer',mode='kinematic_visual_rehearsal',physical_grasp_verified=False,training_episode=False),
    planned_collection=dict(clean=25,hard=25,configuration_status='pending user review',cameras=['cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front'],fps=common['cameras']['fps'],arm_joint_count=7,finger_joint_count=2))
(out/'scene_config.json').write_text(json.dumps(config,indent=2)+'\n')
hold('Initial pose / unsorted objects',0,2)
placements=[]
try:
    counts={k:0 for k in zones}
    for idx,obj in enumerate(objects):
        arm=obj['arm'];rid=robots[arm];pos=np.array(obj['position']);kind=obj['category']
        # Open-vessel grasps are illustrative; no physics grasp assertion.
        grasp=pos+np.array([0,0,.025 if kind=='bowl' else .04 if kind=='cup' else .005])
        above=grasp+[0,0,.16]
        tag=arm+' / '+obj['name']
        move(arm,above,'Approach '+tag,idx)
        ee=move(arm,grasp,'Lower '+tag,idx,seconds=.45)
        offset=pos-ee
        hold('Close gripper / '+tag,idx,.25)
        move(arm,above,'Lift '+tag,idx,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
        slot=counts[kind];counts[kind]+=1
        target=np.array([zones[kind][0]+(-.075 if slot==0 else .075),.16 if kind=='cup' else .19+(slot*.04),pos[2]])
        dest=target-offset
        move(arm,dest+[0,0,.16],'Transfer '+tag,idx,seconds=.85,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
        move(arm,dest,'Place '+tag,idx,seconds=.45,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
        # Position remains the measured end-effector-carried pose at release.
        placements.append(dict(name=obj['name'],category=kind,final_xyz=obj['position']))
        move(arm,dest+[0,0,.16],'Retreat '+tag,idx+1,seconds=.45)
        start=np.array([p.getJointState(rid,j)[0] for j in range(7)])
        for k in range(1,FPS+1):
            t=k/FPS;u=t*t*(3-2*t)
            for j,q in enumerate(start+(np.array(homes[arm])-start)*u):p.resetJointState(rid,j,q)
            emit('Return home / '+arm,idx+1)
        print(f'Sorted {idx+1}/6: {obj["name"]}',flush=True)
    hold('All categories sorted / both arms home',6,3)
    imageio.imwrite(out/'final.png',frame('All categories sorted / both arms home',6))
    checks=[]
    for obj in objects:
        xy=np.array(obj['position'][:2]);center=np.array(zones[obj['category']])
        checks.append(dict(name=obj['name'],inside_target=bool(np.all(np.abs(xy-center)<[.195-.05,.18-.05]))))
    report=dict(preview_complete=True,mode='kinematic_visual_rehearsal',physical_grasp_verified=False,
        training_episode=False,frames=total,fps=FPS,seconds=total/FPS,placements=placements,
        target_region_checks=checks,ik_max_error_m=max(x['error_m'] for x in errors),ik_waypoints=errors,
        both_arms_returned_home=all(np.allclose([p.getJointState(r,j)[0] for j in range(7)],homes[s]) for s,r in robots.items()))
    (out/'preview_report.json').write_text(json.dumps(report,indent=2)+'\n')
finally:
    if writer is not None: writer.close()
    p.disconnect()
