"""CPU visual rehearsal of dual-Franka sorting. NOT a physics grasp rollout.

Real Panda URDF + joint-limited IK; object transport is kinematic. No training
data is emitted. Run with the RoboDojo Python and --runtime pointing to the
isolated pybullet install. Scene JSON is the reusable task specification.
"""
import os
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
zones={}
robots={};homes={}
limits_lo=[-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973]
limits_hi=[2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973]
for arm,spec in common['robot']['arms'].items():
    q=spec['base_quat_wxyz']
    rid=p.loadURDF('franka_panda/panda.urdf',spec['base_pos'],[q[1],q[2],q[3],q[0]],useFixedBase=True)
    homes[arm]=list(common['robot']['initial_joint_pos'])
    for j,value in enumerate(homes[arm]):p.resetJointState(rid,j,value)
    for j in (9,10):p.resetJointState(rid,j,common['robot']['gripper_open_m'])
    robots[arm]=rid
from task_spec import make_scene,wipe_path
scene=make_scene();objects=[]
# Fit reference layout into the shared arms' reachable area.
for spec in scene['objects'].values():
    for key in ('start_xy','goal_xy'):
        spec[key]=[spec[key][0]*.85,spec[key][1]*.65-.17]
scene['wipe']['bounds_xy']=[-.11,-.25,.14,-.02]
scene['objects']['cloth']['start_xy']=[.34,-.20]
scene['objects']['cloth']['goal_xy']=[.34,-.20]
import json
native=json.loads((Path(__file__).parent/'configs/scene_001.json').read_text())
for item in native['objects']:
    spec=scene['objects'][item['name']]
    spec['start_xy']=item['initial'][:2]
    spec['goal_xy']=item['goal_xy']
    spec['radius_m']*=2
scene['wipe']=native['wipe']
colors={'plates':[.55,.79,.87,1],'round':[.1,.4,.6,1],'blocks':[.85,.15,.24,1],'produce':[.18,.6,.12,1],'cloth':[.05,.16,.55,1]}
for name,s in scene['objects'].items():
    kind=s['category'];r=s['radius_m'];h=s['goal_bottom_offset_m']
    pos=s['start_xy']+[Z+(.06 if kind=='produce' else .033 if kind=='plates' else .04 if kind=='round' else .03 if kind=='blocks' else .008)]
    col=colors[kind].copy()
    if 'yellow' in name:col=[.95,.78,.05,1]
    if 'green' in name:col=[.16,.65,.22,1]
    if 'blue' in name:col=[.1,.4,.8,1]
    if kind in ('plates','round'):
        vis=p.createVisualShape(p.GEOM_CYLINDER,radius=.12 if kind=='plates' else .07,length=.066 if kind=='plates' else .076,rgbaColor=col)
    elif kind=='produce':
        vis=p.createVisualShape(p.GEOM_SPHERE,radius=r,rgbaColor=col)
    else:
        half=[r,r,.024] if kind=='blocks' else [.16,.12,.008]
        vis=p.createVisualShape(p.GEOM_BOX,halfExtents=half,rgbaColor=col)
    body=p.createMultiBody(0,-1,vis,pos)
    objects.append(dict(name=name,category=kind,body=body,stem=None,position=pos,arm='right' if kind in ('plates','cloth') else 'left'))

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
    d.text((22,10),'ICL040 / CLEAN TABLE AND RESET',font=font,fill=(244,246,248))
    d.text((22,39),f'{stage} | KINEMATIC PREVIEW - NOT PHYSICS',font=small,fill=(190,208,217))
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

hold('Initial scattered layout',0,1.5)
placements=[]
def home(arm,count):
    rid=robots[arm];start=np.array([p.getJointState(rid,j)[0] for j in range(7)])
    for k in range(1,16):
        t=k/15;u=t*t*(3-2*t)
        for j,q in enumerate(start+(np.array(homes[arm])-start)*u):p.resetJointState(rid,j,q)
        emit('Return home '+arm,count)
try:
    for idx,obj in enumerate(objects[:-1]):
        if os.environ.get('ICL040_RESUME_SORTED'):
            spec=scene['objects'][obj['name']];pos=spec['goal_xy']+[Z+spec['goal_bottom_offset_m']]
            p.resetBasePositionAndOrientation(obj['body'],pos,[0,0,0,1]);obj['position']=pos
            continue
        arm=obj['arm'];pos=np.array(obj['position']);tag=obj['name']
        grasp=pos+[0,0,.035];above=grasp+[0,0,.12]
        move(arm,above,'Approach '+tag,idx,seconds=.3)
        ee=move(arm,grasp,'Grasp '+tag,idx,seconds=.25)
        offset=pos-ee
        move(arm,above,'Lift '+tag,idx,seconds=.3,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
        spec=scene['objects'][tag];target=np.array(spec['goal_xy']+[Z+spec['goal_bottom_offset_m']]);dest=target-offset
        move(arm,dest+[0,0,.12],'Sort '+tag,idx,seconds=.4,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
        move(arm,dest,'Place '+tag,idx,seconds=.3,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
        placements.append(dict(name=tag,final_xyz=obj['position']))
        move(arm,dest+[0,0,.12],'Release '+tag,idx+1,seconds=.25)
        home(arm,idx+1)
    hold('Sorted / center cleared',10,1)
    obj=objects[-1];pos=np.array(obj['position']);grasp=pos+[0,0,.025]
    move('right',grasp+[0,0,.12],'Approach cloth',10,seconds=.4)
    ee=move('right',grasp,'Grasp cloth',10,seconds=.3);offset=pos-ee
    move('right',grasp+[0,0,.12],'Lift cloth',10,seconds=.35,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
    path=wipe_path(scene,Z+.006)
    move('right',np.array(path[0])-offset+[0,0,.10],'Move to cleared center',10,seconds=.5,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
    for i,point in enumerate(path):
        move('right',np.array(point)-offset,'Wipe pass '+str(i+1),10,seconds=.65,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
    point=np.array(path[-1])-offset
    move('right',point+[0,0,.12],'Lift cloth after wiping',10,seconds=.35,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
    dest=np.array(scene['objects']['cloth']['goal_xy']+[Z+.006])-offset
    move('right',dest+[0,0,.12],'Return cloth to lower right',10,seconds=.5,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
    move('right',dest,'Put cloth away',10,seconds=.35,carry=obj,offset=offset,opening=common['robot']['gripper_close_m'])
    move('right',dest+[0,0,.12],'Release cloth',10,seconds=.3)
    home('right',11);home('left',11)
    hold('Complete / cloth returned / arms home',11,2)
    imageio.imwrite(out/'final.png',frame('Complete / KINEMATIC PREVIEW',11))
    report=dict(preview_complete=True,mode='kinematic_visual_rehearsal',physical_grasp_verified=False,physical_wiping_verified=False,training_episode=False,frames=total,fps=FPS,seconds=total/FPS,placements=placements,ik_max_error_m=max(x['error_m'] for x in errors))
    (out/'preview_report.json').write_text(json.dumps(report,indent=2)+'\n')
finally:
    if writer is not None:writer.close()
    p.disconnect()
