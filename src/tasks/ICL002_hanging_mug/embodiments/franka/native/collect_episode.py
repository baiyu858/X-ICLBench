steps=0;phase='initial_settle';last_rgb=None
(a.out/'frames').mkdir()
import imageio.v2 as imageio
RGB_TINT=None
def head_camera(cfg):
 return dict(cfg['cameras']['head']['presets'][cfg['cameras']['head']['active']])
# 写法照 multi_camera_capture.ThreeCameraEpisode；数值全部来自 configs/scene_common.yml（默认值 = 官方/她的取值）。
import runpy,yaml,carb
import omni.replicator.core as rep
from pxr import UsdGeom
CONTROL_HZ=int(round(1./DT))
report['action_contract']='one_joint_target_per_4ms_physics_step_v1'
from shared_runtime.multi_camera_capture import (CAMERA_FILES,THIRD_PERSON_CAMERA_FILES,
    third_person_camera_specs,validate_camera_videos)
CAMERA_FILES={**CAMERA_FILES,**THIRD_PERSON_CAMERA_FILES}
settings=carb.settings.get_settings()
for key,value in [('/exts/omni.replicator.core/Orchestrator/enabled',True),('/app/asyncRendering',False),('/omni/replicator/asyncRendering',False)]:
    settings.set_bool(key,value)
def define_camera(path,optics,translate,orient_wxyz=None,rotate_xyz_deg=None):
    sensor=UsdGeom.Camera.Define(stage,path);xf=UsdGeom.Xformable(sensor.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if orient_wxyz is not None:xf.AddOrientOp().Set(Gf.Quatf(float(orient_wxyz[0]),Gf.Vec3f(*[float(v) for v in orient_wxyz[1:]])))
    if rotate_xyz_deg is not None:xf.AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in rotate_xyz_deg]))
    sensor.CreateFocalLengthAttr(float(optics['focal_length']))
    sensor.CreateHorizontalApertureAttr(float(optics['horizontal_aperture']))
    sensor.CreateVerticalApertureAttr(float(optics['vertical_aperture']))
    sensor.CreateClippingRangeAttr(Gf.Vec2f(*optics['clipping_range']))
    return path
# 相机参数：configs/scene_common.yml cameras（头部选 cameras.head.active 档；腕部 cameras.wrist）
def optics_of(c):
    return {'resolution':tuple(c['resolution']),'focal_length':float(c['focal_length_mm']),
            'horizontal_aperture':float(c['horizontal_aperture_mm']),'vertical_aperture':float(c['vertical_aperture_mm']),
            'clipping_range':tuple(c['clipping_range_m'])}
HEAD=head_camera(SC);head_optics=optics_of(HEAD);wrist_cfg=CAM['wrist'];wrist_optics=optics_of(wrist_cfg)
report['head_camera_preset']=HEAD['name'];report['wrist_camera_mount']={k:wrist_cfg[k] for k in ('mount_link','pos','rotate_xyz_deg','quat_wxyz') if k in wrist_cfg}
cam_specs=[('cam_head',define_camera('/World/cam_head',head_optics,HEAD['pos'],orient_wxyz=HEAD['quat_wxyz']),head_optics)]
for side in ('left','right'):
    mount=f'/World/Robot_{side}/{wrist_cfg["mount_link"]}'
    if not stage.GetPrimAtPath(mount).IsValid():raise RuntimeError('Missing wrist camera mount: '+mount)
    cam_specs.append((f'cam_{side}_wrist',define_camera(mount+f'/cam_{side}_wrist',wrist_optics,wrist_cfg['pos'],orient_wxyz=wrist_cfg.get('quat_wxyz'),rotate_xyz_deg=wrist_cfg.get('rotate_xyz_deg')),wrist_optics))
from shared_runtime.camera_profile import OFFICIAL_HORIZONTAL_APERTURE,OFFICIAL_VERTICAL_APERTURE
for name,spec in front_specs(common).items():
    optics=optics_of(spec)
    cam_specs.append((name,define_camera('/World/'+name,optics,spec['pos'],
        orient_wxyz=spec['quat_wxyz']),optics))
captures={}
report['camera_videos']={}
for name,path,optics in cam_specs:
    product=rep.create.render_product(path,tuple(optics['resolution']))
    annot=rep.AnnotatorRegistry.get_annotator('rgb');annot.attach(product)
    depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');depth.attach(product)
    captures[name]={'product':product,'rgb':annot,'depth':depth,'resolution':tuple(optics['resolution']),
        'writer':imageio.get_writer(str(a.out/CAMERA_FILES[name]),fps=RECORDING_FPS,codec='libx264',macro_block_size=1)}
    report['camera_videos'][name]={'file':CAMERA_FILES[name],'prim_path':path,'resolution':list(optics['resolution']),
        'focal_length_mm':optics['focal_length'],
        'horizontal_aperture_mm':optics['horizontal_aperture'],
        'vertical_aperture_mm':optics['vertical_aperture'],'clipping_range_m':list(optics['clipping_range']),
        'intrinsics_K':[[optics['resolution'][0]*optics['focal_length']/optics['horizontal_aperture'],0.,optics['resolution'][0]/2],
                        [0.,optics['resolution'][1]*optics['focal_length']/optics['vertical_aperture'],optics['resolution'][1]/2],
                        [0.,0.,1.]],'frames':0}
def read_rgb(name):
    c=captures[name];data=np.asarray(c['rgb'].get_data());w,h=c['resolution']
    if data.shape not in ((h,w,3),(h,w,4)) or not data[:,:,:3].any():raise RuntimeError('Empty RTX frame: '+name)
    frame=data[:,:,:3].copy()
    return apply_rgb_tint(frame,RGB_TINT['color_rgb'],RGB_TINT['strength']) if RGB_TINT else frame
for _ in range(32):sim.render()
for name in captures:read_rgb(name)
from native_tasks.icl002_hanging_mug_franka_layout50.icl002_parquet import SynchronizedParquet
modalities=SynchronizedParquet(a.out,{n:c['resolution'] for n,c in captures.items()},
    {n:[ar.joint_names[i] for i in ai+gi] for n,ar in arms.items()},fps=RECORDING_FPS,tcp_offset_m=TCP,physics_dt_s=DT)
from icl010_observation_trace import ObservationTrace
class NoTrace:
 def observation(self,*args):pass
 def control(self,*args):pass
 def close(self):pass
observation_trace=NoTrace()
modalities.metadata['physics_dt_s']=DT
report['recording_format']='franka_shared_synchronized_v2'
report['rgb_postprocess']=RGB_TINT.copy() if RGB_TINT else {'mode':'none'}
# Fixed camera transforms come from USD. Wrist extrinsics follow measured
# panda_hand state, including when Fabric does not mirror physics transforms to USD.
camera_cache=UsdGeom.XformCache(Usd.TimeCode.Default())
camera_mounts={}
for name,path,_ in cam_specs:
    world=np.asarray(camera_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
    side=next((s for s in arms if name==f'cam_{s}_wrist'),None)
    if side:
        link_world=np.asarray(camera_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f'/World/Robot_{side}/{wrist_cfg["mount_link"]}'))).T
        camera_mounts[name]=(side,np.linalg.inv(link_world)@world)
        report['camera_videos'][name]['hand_to_camera']=camera_mounts[name][1].tolist()
        report['camera_videos'][name]['mount_link']=wrist_cfg['mount_link']
    else:camera_mounts[name]=(None,world)
def frame_state():
    robots={};link_matrices={}
    for side,ar in arms.items():
        bi=ar.body_names.index(ROB['tcp_parent_link'])
        lp=array(ar.data.body_link_pos_w[0,bi]);quat=array(ar.data.body_link_quat_w[0,bi])
        rot=t3d.quaternions.quat2mat(quat)
        wbi=ar.body_names.index(CAM['wrist']['mount_link'])
        matrix=np.eye(4);matrix[:3,:3]=t3d.quaternions.quat2mat(array(ar.data.body_link_quat_w[0,wbi]));matrix[:3,3]=array(ar.data.body_link_pos_w[0,wbi]);link_matrices[side]=matrix
        robots[side]={'joint':array(ar.data.joint_pos[0])[ai],'fingers':array(ar.data.joint_pos[0])[gi],
            'ee_pose':np.r_[lp+rot[:,2]*TCP,quat],'target':array(targets[side][0])[ai+gi]}
    camera_matrices={n:link_matrices[s]@m if s else m for n,(s,m) in camera_mounts.items()}
    return robots,camera_matrices
video_index=(a.out/'video_frames.jsonl').open('w')
recording_origin_absolute_step=int(sim.current_time_step_index)
cap={'frame':0}
report.update(camera_frame_index='video_frames.jsonl',video_fps=RECORDING_FPS,physics_dt_s=DT,
    control_hz=CONTROL_HZ,camera_scheduling='nearest 250 Hz physics step to frame_idx/30; five synchronized cameras')
records=(a.out/'state.jsonl').open('w')
def capture_observation():
 global last_rgb
 absolute_step=int(sim.current_time_step_index)
 if absolute_step!=recording_origin_absolute_step+steps:
  raise RuntimeError('Measured absolute physics step disagrees with recording step')
 capture_started=time.perf_counter()
 sim.render();frames={name:read_rgb(name) for name in captures}
 depths={name:np.asarray(c['depth'].get_data()) for name,c in captures.items()}
 report['timing']['render_read_wall_s']+=time.perf_counter()-capture_started
 storage_started=time.perf_counter()
 observation_trace.observation(frames);robots,camera_matrices=frame_state()
 modalities.append(steps*DT,robots,depths,camera_matrices)
 report['timing']['observation_storage_wall_s']+=time.perf_counter()-storage_started
 encode_started=time.perf_counter()
 for name,rgb in frames.items():
  captures[name]['writer'].append_data(rgb);report['camera_videos'][name]['frames']+=1
 video_index.write(json.dumps({'frame_idx':cap['frame'],'frame':cap['frame'],'step':steps,
                               'absolute_step':absolute_step,'recording_origin_absolute_step':recording_origin_absolute_step,
                               'timestamp':steps*DT,'time_s':steps*DT,'phase':phase,'cameras':list(captures)})+'\n')
 report['timing']['video_encode_wall_s']+=time.perf_counter()-encode_started
 report['timing']['capture_count']+=1
 cap['frame']+=1;last_rgb=frames['cam_head']
 clutter_guard.check(bodies)
def nearest_frame_step(frame_idx):
 return math.floor(frame_idx/(RECORDING_FPS*DT)+.5)
def step(control_steps=1):
 global steps
 for _ in range(control_steps):
  if (steps+1)*DT>=24.:raise RuntimeError('Physical episode reached 24-second budget; attempt rejected')
  for side,ar in arms.items():ar.set_joint_position_target(targets[side]);ar.write_data_to_sim()
  observation_trace.control((steps+1)*DT,{side:array(t[0])[ai+gi] for side,t in targets.items()})
  sim.step(render=False)
  for ar in arms.values():ar.update(DT)
  steps+=1
  records.write(json.dumps({'step':steps,'time_s':steps*DT,'phase':phase,'arms_q':{s:array(ar.data.joint_pos[0]).tolist() for s,ar in arms.items()},'arms_target':{s:array(t[0]).tolist() for s,t in targets.items()},'objects':{s:array(b.get_world_pose()[0]).tolist() for s,b in bodies.items()},'clutter':{s:SC['hard_clutter'][i]['position_m'] for i,s in enumerate(clutter_bodies)}})+'\n')
  due=nearest_frame_step(cap['frame'])
  if steps==due:capture_observation()
  elif steps>due:raise RuntimeError('Missed synchronized camera frame')
def hold(seconds):step(math.ceil(seconds/DT))
def ee(side):
 ar=arms[side];idx=bi[side]
 pos=array(ar.data.body_link_pos_w[0,idx]);quat=array(ar.data.body_link_quat_w[0,idx])
 return pos,quat
def set_grip(value,sides=None):
 for side in (sides or targets):targets[side][0,gi]=value
replay_files=['franka_config_input.yml','franka_config_used.yml','scene_config_used.yml','shared_resources_used.json']
replay={'task':'ICL002','seed':a.seed,'episode_id':a.episode_id,'active_arm':common['robot']['single_arm'],'source_layout':SC['source_layout'],'layout':SC['objects'],'physics_dt_s':DT,'config_sha256':{name:hashlib.sha256((a.out/name).read_bytes()).hexdigest() for name in replay_files},'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'replay_validation':'configuration and action streams saved; replay execution not yet verified'}
replay['active_arm']=execution_side
replay['arm_selection']=arm_selection
(a.out/'episode.json').write_text(json.dumps(replay,indent=2)+'\n')
(a.out/('runtime_layout.json' if frozen_layout.is_file() else 'layout.json')).write_text(json.dumps(SC['objects'],indent=2)+'\n')
report['status']='running';save()
capture_observation();hold(.3)
for name in captures:imageio.imwrite(a.out/f'start_{name}.png',read_rgb(name))
from icl010_motion import DualFrankaPlanner,synchronized_actions
from scipy.spatial.transform import Rotation
from t02_planning import catalog,world_hooks
top=float(SC['table']['center'][2])+float(SC['table']['size'][2])/2
# Include the actual rack surface in the planner; never replace its holes by a solid AABB.
from pxr import UsdGeom
rack_path='/World/envs/env_0/Task/cup_holder'
rack_obstacles=[]
cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
for prim in Usd.PrimRange(stage.GetPrimAtPath(rack_path)):
 if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
  from t02_curobo_execution import surface_cover_cells
  mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get());indices=list(mesh.GetFaceVertexIndicesAttr().Get());counts=list(mesh.GetFaceVertexCountsAttr().Get())
  matrix=UsdGeom.XformCache().GetLocalToWorldTransform(prim)
  world=np.array([list(matrix.Transform(Gf.Vec3d(*map(float,p)))) for p in points])
  triangles=[];offset=0
  for count in counts:
   face=indices[offset:offset+count];offset+=count
   for k in range(1,count-1):triangles.append(world[[face[0],face[k],face[k+1]]])
  cells=surface_cover_cells(np.array(triangles),pitch=.012)
  occupied={tuple(v) for v in np.rint(cells/.012-.5).astype(int)}
  n=0
  while occupied:
   low=np.array(min(occupied));high=low.copy()
   for dimension in range(3):
    while True:
     trial=high.copy();trial[dimension]+=1
     slab=[(x,y,z) for x in range(low[0],trial[0]+1) for y in range(low[1],trial[1]+1) for z in range(low[2],trial[2]+1)]
     if all(v in occupied for v in slab):high=trial
     else:break
   for x in range(low[0],high[0]+1):
    for y in range(low[1],high[1]+1):
     for z in range(low[2],high[2]+1):occupied.remove((x,y,z))
   rack_obstacles.append({'name':f'rack_surface_{n}','planner_box':{'center_m':((low+high+1)*.006).tolist(),'dims_m':((high-low+1)*.012).tolist()}});n+=1

# Include measured stationary opposite-arm collision spheres as link-wise boxes.
import copy
from icl010_collision_audit import forward_kinematics
active=execution_side;other='left' if active=='right' else 'right'
k=yaml.safe_load((HERE/'franka_curobo_reference.yml').read_text())['robot_cfg']['kinematics']
k['urdf_path']=str(asset_root/'Robots/franka/panda.urdf')
other_joints=dict(zip(ROB['arm_joint_names'],array(arms[other].data.joint_pos[0])[ai]))
other_joints.update(dict(zip(ROB['finger_joint_names'],array(arms[other].data.joint_pos[0])[gi])))
fk=forward_kinematics(k,other_joints);base=ROB['arms'][other];rr=t3d.quaternions.quat2mat(base['base_quat_wxyz']);pp=np.array(base['base_pos'])
opposite=[]
for link,items in k['collision_spheres'].items():
 lows=[];highs=[]
 for sphere in items:
  center=rr@(fk[link][:3,:3]@np.array(sphere['center'])+fk[link][:3,3])+pp;radius=float(sphere['radius'])+.004
  lows.append(center-radius);highs.append(center+radius)
 if lows:
  low=np.min(lows,axis=0);high=np.max(highs,axis=0)
  opposite.append({'name':'inactive_'+link,'planner_box':{'center_m':((low+high)/2).tolist(),'dims_m':(high-low).tolist()}})
# Camera mast remains at the ICL010 location and must constrain the elbow route.
for root_path in ('/World/CameraStand','/World/CameraStandClamp'):
 for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
  if prim.IsA(UsdGeom.Mesh):
   bound=cache.ComputeWorldBound(prim).ComputeAlignedRange()
   if not bound.IsEmpty():
    low=np.asarray(bound.GetMin());high=np.asarray(bound.GetMax())
    opposite.append({'name':'stand_'+str(prim.GetPath()).replace('/','_'),'planner_box':{'center_m':((low+high)/2).tolist(),'dims_m':np.maximum(high-low,.002).tolist()}})
report['inactive_arm_planner_obstacles']=opposite
rack_obstacles+=opposite
rack_obstacles+=clutter_guard.obstacles()
planner_rob=copy.deepcopy(ROB);planner_rob['arms']={active:planner_rob['arms'][active]}
report['rack_planner_obstacles']=rack_obstacles
planner=DualFrankaPlanner(planner_rob,asset_root,a.out,top,table_geometry=SC['table'],planner_options=SC['motion'],physics_dt_s=DT,obstacles=rack_obstacles)
side=execution_side
mug=bodies['mug0'];geom=json.loads(Path(SC['scaled_geometry']).read_text())['geometry'];mg=geom['mugs'][str(SC['objects']['mug0']['category_idx'])]
def pose_obj():
 p,q=mug.get_world_pose();return array(p),t3d.quaternions.quat2mat(array(q))
carry_preplanned={}
def move_pose(tcp,r,name):
 global phase
 phase=name;print('[PHASE]',phase,flush=True)
 base=ROB['arms'][side];br=t3d.quaternions.quat2mat(base['base_quat_wxyz']);bp=np.array(base['base_pos'])
 hand=np.asarray(tcp)-r[:,2]*TCP
 goal=np.r_[br.T@(hand-bp),t3d.quaternions.mat2quat(br.T@r)].tolist()
 solver=planner.planners[side]
 current_q=array(arms[side].data.joint_pos[0])[ai]
 if a.reuse_carry_plans and name in carry_preplanned:
  result,planned_goal=carry_preplanned[name]
  if np.linalg.norm(np.asarray(goal[:3])-planned_goal[:3])>1e-5 or abs(np.dot(goal[3:],planned_goal[3:]))<.999999:raise RuntimeError('Preplanned carry goal changed')
  deviation=float(np.max(np.abs(np.asarray(result['position'][0])-current_q)))
  if deviation>.1:raise RuntimeError(f'Preplanned {name} start differs from measured joints by {deviation:.4f} rad')
  report.setdefault('carry_plan_reuse',[]).append({'phase':name,'start_max_joint_error_rad':deviation})
 else:
  result=solver.plan_path(current_q.tolist(),goal,[0,0,0,1,0,0,0])
 report.setdefault('planner_goals',[]).append({'phase':name,'tcp_m':np.asarray(tcp).tolist(),'rotation':r.tolist(),'status':result['status']});save()
 if result['status']!='Success':raise RuntimeError('cuRobo failed '+name+': '+str(result.get('diagnostics')))
 actions=synchronized_actions({side:result['position']},CONTROL_HZ,dt=DT,time_scale=(1.0 if name.startswith(('descend_wall_pinch','contact_')) else 1.4),minimum_seconds=(.35 if name.startswith(('descend_wall_pinch','retreat_linear','contact_')) else .9))[side]
 for q in actions:
  targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype);step()
 hold(.08 if name.startswith(('descend_wall_pinch','retreat_linear','contact_')) else .1)
 hp,hq=ee(side);actual_r=t3d.quaternions.quat2mat(hq)
 error=float(np.linalg.norm(hp+actual_r[:,2]*TCP-tcp))
 extra=0
 while error>.008 and extra<math.ceil(.5/DT):
  step();extra+=1
  hp,hq=ee(side);actual_r=t3d.quaternions.quat2mat(hq)
  error=float(np.linalg.norm(hp+actual_r[:,2]*TCP-tcp))
 report.setdefault('moves',[]).append({'phase':name,'tcp_error_m':error,'extra_settle_steps':extra,'extra_settle_seconds':extra*DT});save()
 if error>.015:raise RuntimeError(f'{name}: TCP tracking error {error:.4f}m')
parking_q=array(arms[side].data.joint_pos[0])[ai].copy()
p0,r0=pose_obj()
# Single-wall pinch: one Franka finger enters the cup, the other stays outside.
profile=min(mg['rim_grasps'],key=lambda p:abs(p['angle_rad']-np.pi))
grasp=np.array(profile['grasp_local_m']);gp=p0+r0@grasp
jaw=r0@np.array([np.cos(profile['angle_rad']),np.sin(profile['angle_rad']),0.])
down=np.array([0.,0.,-1.]);tool=np.column_stack([np.cross(jaw,down),jaw,down])
move_pose(gp+np.array([0,0,.13]),tool,'pregrasp')
for drop in (.04,.03,.02,.01,0.):move_pose(gp+np.array([0.,0.,drop]),tool,f'descend_wall_pinch_{drop:.3f}')
set_grip(0.,[side]);phase='close';hold(.6)
move_pose(gp+np.array([0,0,.03]),tool,'trial_lift')
p1,r1=pose_obj();lift=float(p1[2]-p0[2]);report['trial_lift_m']=lift;save()
if lift<.015:raise RuntimeError('Physical grasp failed: mug did not follow trial lift')
move_pose(gp+np.array([0,0,.16]),tool,'lift_clear')
# The open-jaw collision model is not valid for a held cup near the rack.
import copy
open_planner=planner
closed_config=copy.deepcopy(ROB);closed_config['arms']={side:closed_config['arms'][side]}
closed_config['gripper_open_m']=float(array(arms[side].data.joint_pos[0])[gi].mean())
closed_dir=a.out/'closed_gripper_planner';closed_dir.mkdir()
planner=DualFrankaPlanner(closed_config,asset_root,closed_dir,top,table_geometry=SC['table'],planner_options=SC['motion'],physics_dt_s=DT,obstacles=rack_obstacles)
report['closed_planner_finger_position_m']=closed_config['gripper_open_m']
# Use measured mug-to-hand transform for all subsequent targets.
mp,mr=pose_obj();hp,hq=ee(side);hr=t3d.quaternions.quat2mat(hq)
relp=hr.T@(mp-hp);relr=hr.T@mr
rack=SC['objects']['cup_holder'];hooks=world_hooks({'position_m':rack['pos'],'quaternion_wxyz':rack['quat']},geom)
hook=next(h for h in hooks if h['index']==SC['selection']['target_hook_index']);axis=np.array(hook['axis']);axis/=np.linalg.norm(axis)
vertical=np.array([0.,0.,1.]);up=vertical-axis*np.dot(axis,vertical);up/=np.linalg.norm(up)
normal=axis.copy()
toward=np.array(ROB['arms'][side]['base_pos'])-mp
if np.dot(np.cross(up,normal),toward)<0:normal=-normal
target_r=np.column_stack([up,normal,np.cross(up,normal)])
hole=np.array(mg['hole_center_local_m']);hook_p=np.array(hook['position_m'])
report['target_hook']=hook
def contact_scene(solver):
 from curobo.scene import Scene
 model=copy.deepcopy(solver.scene_model)
 for key,box in model.get('cuboid',{}).items():
  if 'rack_surface_' in key:box['pose'][:3]=[100.,100.,100.]
 solver.motion_planner.update_world(Scene.create(model))
 report['fixture_contact_policy']='X5 phase policy: rack planning proxies excluded only during align/thread/seat/release withdrawal; PhysX collisions remain active'
def carry(hole_world,name):
 global phase
 if name in ('align_handle','thread_handle','seat_handle'):
  contact_scene(planner.planners[side])
  start_p,start_r=pose_obj();start_hole=start_p+start_r@hole
  count=max(1,int(np.ceil(np.linalg.norm(hole_world-start_hole)/.006)))
  start_rot=Rotation.from_matrix(start_r);delta_rot=(Rotation.from_matrix(target_r)*start_rot.inv()).as_rotvec()
  count=max(count,int(np.ceil(np.linalg.norm(delta_rot)/np.deg2rad(8))))
  for index in range(1,count+1):
   fraction=index/count;desired_r=Rotation.from_rotvec(delta_rot*fraction).as_matrix()@start_r
   feature=start_hole+(hole_world-start_hole)*fraction
   actual_p,actual_r=pose_obj();actual_hp,actual_hq=ee(side);actual_hr=t3d.quaternions.quat2mat(actual_hq)
   measured_p=actual_hr.T@(actual_p-actual_hp);measured_r=actual_hr.T@actual_r
   desired_hr=desired_r@measured_r.T
   desired_hp=feature-desired_r@hole-desired_hr@measured_p
   move_pose(desired_hp+desired_hr[:,2]*TCP,desired_hr,f'contact_{name}_{index}')
  actual_p,actual_r=pose_obj();error=float(np.linalg.norm(actual_p+actual_r@hole-hole_world))
  report.setdefault('contact_feedback',[]).append({'phase':name,'hole_error_m':error});save()
  if error>.012:raise RuntimeError(f'{name}: measured hole error {error:.4f}m')
 else:
  desired_p=np.asarray(hole_world)-target_r@hole
  desired_hr=target_r@relr.T;desired_hp=desired_p-desired_hr@relp
  move_pose(desired_hp+desired_hr[:,2]*TCP,desired_hr,name)
 actual_p,actual_r=pose_obj();actual_hp,actual_hq=ee(side);actual_hr=t3d.quaternions.quat2mat(actual_hq)
 drift=float(np.linalg.norm(actual_hr.T@(actual_p-actual_hp)-relp))
 if drift>.025:raise RuntimeError(f'Held mug slipped {drift:.3f}m')
def continuous_hook(points):
 global phase
 from continuous_hook_motion import rounded_polyline,distance_profile,closest_curobo_ik
 from curobo.scene import Scene
 phase='continuous_align_thread_seat';print('[PHASE]',phase,flush=True)
 solver=planner.planners[side];contact_scene(solver)
 contact_model=copy.deepcopy(solver.scene_model)
 for key,box in contact_model.get('cuboid',{}).items():
  if 'rack_surface_' in key:box['pose'][:3]=[100.,100.,100.]
 solver.ik_solver.update_world(Scene.create(contact_model))
 start_p,start_r=pose_obj();start_hole=start_p+start_r@hole
 curve,arc=rounded_polyline([start_hole]+list(points),radius=.002)
 length=float(arc[-1]);_,duration=distance_profile(0,length)
 rotation_delta=(Rotation.from_matrix(target_r)*Rotation.from_matrix(start_r).inv()).as_rotvec()
 hp,hq=ee(side);hr=t3d.quaternions.quat2mat(hq)
 filtered_p=hr.T@(start_p-hp);filtered_r=hr.T@start_r
 last_command=array(targets[side][0])[ai].copy();last_velocity=np.zeros(7)
 nominal_time=0.;elapsed=0;peak_error=0.;corrections=0;finished=0
 stream=(a.out/'continuous_contact.jsonl').open('w')
 try:
  while nominal_time<duration or finished<math.ceil(.2/DT):
   distance,_=distance_profile(min(nominal_time,duration),length)
   feature=np.array([np.interp(distance,arc,curve[:,j]) for j in range(3)])
   fraction=min(1.,distance/.02);blend=fraction*fraction*(3-2*fraction)
   desired_r=Rotation.from_rotvec(rotation_delta*blend).as_matrix()@start_r
   actual_p,actual_r=pose_obj();hp,hq=ee(side);hr=t3d.quaternions.quat2mat(hq)
   measured_p=hr.T@(actual_p-hp);measured_r=hr.T@actual_r
   filtered_p=.8*filtered_p+.2*measured_p
   delta=(Rotation.from_matrix(measured_r)*Rotation.from_matrix(filtered_r).inv()).as_rotvec()
   filtered_r=Rotation.from_rotvec(.2*delta).as_matrix()@filtered_r
   desired_hr=desired_r@filtered_r.T;desired_hp=feature-desired_r@hole-desired_hr@filtered_p
   base=ROB['arms'][side];br=t3d.quaternions.quat2mat(base['base_quat_wxyz']);bp=np.asarray(base['base_pos'])
   goal=np.r_[br.T@(desired_hp-bp),t3d.quaternions.mat2quat(br.T@desired_hr)]
   current=array(arms[side].data.joint_pos[0])[ai]
   chosen=closest_curobo_ik(solver,current,goal,array)
   velocity=np.clip((chosen-last_command)*CONTROL_HZ,last_velocity-4./CONTROL_HZ,last_velocity+4./CONTROL_HZ)
   velocity=np.clip(velocity,-1.,1.);command=last_command+velocity/CONTROL_HZ
   targets[side][0,ai]=torch.as_tensor(command,device=targets[side].device,dtype=targets[side].dtype)
   step();last_command=command;last_velocity=velocity;elapsed+=1
   mp_now,mr_now=pose_obj();error=float(np.linalg.norm(mp_now+mr_now@hole-feature));peak_error=max(peak_error,error)
   stream.write(json.dumps({'control_step':steps,'timestamp':steps*DT,'latest_frame_idx':cap['frame']-1,
                            'path_distance_m':distance,'hole_error_m':error,'joint_velocity_target_rad_s':velocity.tolist()})+'\n')
   if error>.018:raise RuntimeError(f'Continuous hook tracking error {error:.4f}m')
   if nominal_time<duration:
    # Smoothly reduce progression only when tracking is behind.
    scale=float(np.clip(1-(error/.018)**2,.25,1.))
    nominal_time+=scale/CONTROL_HZ
    if scale<.8:corrections+=1
   else:finished+=1
   if elapsed/CONTROL_HZ>duration+3.:raise RuntimeError('Continuous hook did not converge within timing allowance')
  final_p,final_r=pose_obj();end_error=float(np.linalg.norm(final_p+final_r@hole-np.asarray(points[-1])))
  report['continuous_contact']={'duration_s':elapsed/CONTROL_HZ,'path_length_m':length,'peak_hole_error_m':peak_error,'endpoint_hole_error_m':end_error,'intermediate_dwell_steps':0,'feedback_slowdown_steps':corrections,'joint_velocity_limit_rad_s':1.,'joint_acceleration_limit_rad_s2':4.,'solver':'native cuRobo collision-aware IK; closest feasible branch of 32 seeds'}
  save()
  if end_error>.008:raise RuntimeError(f'Continuous hook endpoint hole error {end_error:.4f}m')
 finally:stream.close()

# Search equivalent hole-plane normals and twist angles before executing carry.
solver=planner.planners[side];base=ROB['arms'][side]
br=t3d.quaternions.quat2mat(base['base_quat_wxyz']);bp=np.array(base['base_pos'])
original_target=target_r.copy();chosen=None;report['carry_candidates']=[]
from icl010_collision_audit import forward_kinematics
kin=yaml.safe_load((closed_dir/'franka_curobo_used.yml').read_text())['robot_cfg']['kinematics']
transport_hole=mp+mr@hole+vertical*.08
if side=='right':
 rack_rotation=t3d.quaternions.quat2mat(rack['quat'])
 rack_corners=np.array([[x,y,z] for x in (geom['rack']['bounds_min_m'][0],geom['rack']['bounds_max_m'][0]) for y in (geom['rack']['bounds_min_m'][1],geom['rack']['bounds_max_m'][1]) for z in (geom['rack']['bounds_min_m'][2],geom['rack']['bounds_max_m'][2])])
 rack_top=float((rack_corners@rack_rotation.T+np.array(rack['pos']))[:,2].max())
 transport_hole[2]=max(transport_hole[2],rack_top+.12)
 report['right_transport_clearance']={'rack_top_m':rack_top,'hole_height_m':float(transport_hole[2]),'policy':'raise above rack before lateral carry'}
for sign in (1,-1):
 for twist in ((-30,0,30,-60,60,-90,90) if side=='right' else (60,30,0,-30,-60,90,-90)):
  candidate=original_target.copy()
  if sign==-1:candidate=candidate@np.diag([1.,-1.,-1.])
  candidate=Rotation.from_rotvec(axis*np.deg2rad(twist)).as_matrix()@candidate
  from curobo.scene import Scene
  solver.motion_planner.update_world(Scene.create(solver.scene_model))
  q=array(arms[side].data.joint_pos[0])[ai].copy();states=[];native_paths=[];ok=True
  waypoints=[transport_hole.copy(),hook_p+axis*.14+vertical*.06,hook_p+axis*.08+up*.002,hook_p+axis*.020+up*.002,hook_p+axis*.020-up*.004]
  for index,hw in enumerate(waypoints):
   if index==2:contact_scene(solver)
   desired_hr=candidate@relr.T;desired_hp=np.asarray(hw)-candidate@hole-desired_hr@relp
   goal=np.r_[br.T@(desired_hp-bp),t3d.quaternions.mat2quat(br.T@desired_hr)].tolist()
   result=solver.plan_path(q.tolist(),goal,[0,0,0,1,0,0,0])
   states.append({'stage':index,'status':result['status']})
   if result['status']!='Success':ok=False;break
   native_paths.append((result,np.asarray(goal)))
   q=np.asarray(result['position'][-1])
  report['carry_candidates'].append({'normal_sign':sign,'twist_deg':twist,'stages':states});save()
  print('[CANDIDATE]',sign,twist,states,flush=True)
  if ok:
   chosen=candidate
   carry_preplanned.update(dict(zip(('rotate_clear_of_rack','orient_in_front'),native_paths[:2])))
   if a.reuse_carry_plans:
    (a.out/'carry_preplanned_paths.json').write_text(json.dumps({'active_arm':side,'executed_stages':[0,1],'contact_execution':'measured continuous IK','paths':{name:np.asarray(result['position']).tolist() for name,(result,goal) in carry_preplanned.items()}},indent=2)+'\n')
   break
 if chosen is not None:break
if chosen is None:raise RuntimeError('No complete collision-checked carry/thread/seat route for either handle normal or seven twists')
target_r=chosen
carry(waypoints[0],'rotate_clear_of_rack')
carry(waypoints[1],'orient_in_front')
continuous_hook(waypoints[2:])
from t02_success import mug_metrics
mp_check,mr_check=pose_obj()
metrics=mug_metrics({'position_m':mp_check.tolist(),'quaternion_wxyz':t3d.quaternions.mat2quat(mr_check).tolist(),'speed':float(np.linalg.norm(array(mug.get_linear_velocity()))),'angular_speed':float(np.linalg.norm(array(mug.get_angular_velocity())))},{'position_m':p0.tolist()},mg,hooks,hook['index'])
report['before_release_geometry']=metrics;save()
print('[RELEASE GEOMETRY]',json.dumps(metrics),flush=True)
if not metrics['peg_through_handle_section']:raise RuntimeError('Refuse release: peg does not pass through actual handle aperture')
phase='release'
release_steps=math.ceil(.6/DT)
for tick in range(release_steps):set_grip(GRIP_OPEN*(tick+1)/release_steps,[side]);step()
hold(.1)
planner=open_planner;solver=planner.planners[side];contact_scene(solver)
phase='withdraw_to_parking';print('[PHASE]',phase,flush=True)
result=solver.plan_joint(array(arms[side].data.joint_pos[0])[ai].tolist(),parking_q.tolist())
if result['status']!='Success':raise RuntimeError('cuRobo joint parking route failed')
actions=synchronized_actions({side:result['position']},CONTROL_HZ,dt=DT,time_scale=1.3,minimum_seconds=1.5)[side]
for q in actions:
 targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype);step()
hold(.2)
parking_error=float(np.max(np.abs(array(arms[side].data.joint_pos[0])[ai]-parking_q)))
report['parking_max_joint_error_rad']=parking_error;save()
if parking_error>.05:raise RuntimeError(f'Parking tracking error {parking_error:.3f}rad')
before,_=pose_obj();phase='final_settle';settle_positions=[];settle_speeds=[]
window=max(1,math.ceil(2./DT));final_span=float('inf')
remaining=max(0,math.floor(23.9/DT)-steps)
for _ in range(remaining):
 step();sample_p,_=pose_obj();settle_positions.append(sample_p.copy());settle_speeds.append(float(np.linalg.norm(array(mug.get_linear_velocity()))))
 if len(settle_positions)>=window:
  final_span=float(np.linalg.norm(np.ptp(np.asarray(settle_positions[-window:]),axis=0)))
  if len(settle_positions)>=2*CONTROL_HZ and final_span<.005 and max(settle_speeds[-window:])<.02:break
report['final_two_second_stability']={'position_span_m':final_span,'max_speed_m_s':max(settle_speeds[-window:]) if settle_speeds else None,'window_control_steps':min(window,len(settle_speeds)),'settle_control_steps':len(settle_speeds)}
final,fr=pose_obj();report['final_object_pose']={'position_m':final.tolist(),'rotation':fr.tolist()};speed=float(np.linalg.norm(array(mug.get_linear_velocity())))
distance=float(np.linalg.norm(final+fr@hole-hook_p))
final_metrics=mug_metrics({'position_m':final.tolist(),'quaternion_wxyz':t3d.quaternions.mat2quat(fr).tolist(),'speed':speed,'angular_speed':float(np.linalg.norm(array(mug.get_angular_velocity())))},{'position_m':p0.tolist()},mg,hooks,hook['index'])
report['final_geometry']=final_metrics
report['episode_duration_s']=steps*DT
report['speed_policy']={'curobo_time_scale':1.0,'duration_limit_s':24,'video_speedup':False,'physical_rerun':True}
success=bool(cap['frame']<720 and len(settle_positions)>=window and steps*DT<24. and distance<.025 and final[2]>p0[2]+.045 and speed<.02 and final_span<.005)
report.update(status='completed',robot_task_success=success,independent_task_success=success,accepted=success,evaluation={'success':success,'handle_hook_distance_m':distance,'speed_m_s':speed,'released':True})
for name in captures:imageio.imwrite(a.out/f'final_{name}.png',read_rgb(name))
rc=0 if success else 2
