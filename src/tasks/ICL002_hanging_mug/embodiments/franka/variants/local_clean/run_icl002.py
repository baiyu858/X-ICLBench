"""ICL002 hanging mug with dual Franka scene and physical single-arm expert.
Five-camera ICL053 recording structure, seven joints per arm. GPU validation required.
"""
import argparse,json,os,sys,subprocess,traceback,math,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=Path('/data0/ouziyi/workspace/RoboDojo')
SHARED=Path('/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo')
sys.path.insert(0,str(HERE.parents[1]))
from franka_config import load_config,save_snapshot,apply_scene_config,front_specs,physics_dt
sys.path[:0]=[str(HERE),'/data0/kangning/workspace/franka_validation_kn/native_tasks/icl010_shoebox_aligned_release_v19',str(SHARED),str(REPO),'/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/task_packages/T02_hanging_mug/tools']

def main():
 wall_started=time.perf_counter()
 import yaml
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--preview-cameras',action='store_true')
 p.add_argument('--config',type=Path,default=HERE/'scene_icl002.yml')
 p.add_argument('--franka-config',type=Path,default=HERE/'franka_icl010_reference.yml')
 p.add_argument('--table-style',default='clean',choices=['clean','red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue'])
 p.add_argument('--franka-usd',type=Path)
 p.add_argument('--asset-root',type=Path)
 p.add_argument('--gpu',type=int,default=1);p.add_argument('--graphics-gpu',type=int)
 p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',action='store_true')
 p.add_argument('--tracking-settle-seconds',type=float,default=8.)
 p.add_argument('--motion-backend',choices=['curobo','dls'])
 p.add_argument('--speed-profile',choices=['cautious','balanced'],default='cautious')
 p.add_argument('--tracking-stall-seconds',type=float,default=3.)
 a=p.parse_args()
 if not (math.isfinite(a.tracking_settle_seconds) and math.isfinite(a.tracking_stall_seconds) and a.tracking_settle_seconds>0 and a.tracking_stall_seconds>0):p.error('Tracking time budgets must be positive finite seconds')
 from icl010_output import create_output_directory
 requested_out=a.out.resolve();a.out=create_output_directory(requested_out)
 if a.out!=requested_out:print(f'[OUTPUT] Existing directory preserved: {requested_out}',flush=True)
 print(f'[OUTPUT] {a.out}',flush=True)
 common=load_config(a.franka_config)
 requested_scene=yaml.safe_load(a.config.read_text())
 if requested_scene.get('initial_pose_override'):
  for side,joints in requested_scene['initial_pose_override']['arm_joint_radians'].items():common['robot']['arms'][side]['initial_joint_pos']=joints
  common['_task_pose_override_source']=str(a.config.resolve())
 DT=physics_dt(common);common_snapshot=save_snapshot(a.out,common)
 print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
 SC=apply_scene_config(yaml.safe_load(a.config.read_text()),common);SC.setdefault('motion',{});SC['motion']['backend']=a.motion_backend or SC['motion'].get('backend','curobo');CAM=SC['cameras'];ROB=SC['robots'];TCP=ROB['tcp_offset_m'];GRIP_OPEN=float(ROB['gripper_open_m']);GRIP_CLOSE=float(ROB['gripper_close_m'])
 from icl010_speed import configure_motion,minimum_duration
 SC['motion']=configure_motion(SC['motion'],a.speed_profile)
 from shared_runtime.table_appearance import sample_table_appearance,HARD_TABLE_STYLES
 SC['table_appearance']=sample_table_appearance(a.seed,{'styles':[a.table_style]}) if a.table_style!='clean' else {'style':'clean','kind':'clean','physics_modified':False}
 SC['future_hard_table_styles']=list(HARD_TABLE_STYLES)
 # Keep a candidate's fingertip clearance when the authoritative TCP convention changes.
 grasp_cfg=SC.get('grasp',{})
 reference_tcp=float(grasp_cfg.get('tcp_reference_m',TCP))
 for candidate in grasp_cfg.get('candidates',[]):candidate['tcp_height_m']=float(candidate['tcp_height_m'])+reference_tcp-TCP
 grasp_cfg['tcp_reference_m']=TCP
 SC.setdefault('workspace_policy',{})
 SC['workspace_policy']['table_front_y_m']=float(SC['table']['center'][1]-SC['table']['size'][1]/2)
 SC['workspace_policy']['table_top_z_m']=float(SC['table']['center'][2]+SC['table']['size'][2]/2)
 SC['workspace_policy']['table_source']=common['_source']
 SC['workspace_policy']['reason']='Table geometry comes from common configuration; waypoint heights are relative to its top'
 if a.franka_usd is None:a.franka_usd=Path(common['robot']['usd_path'])
 for spec in SC['objects'].values():spec['usd']=str((a.config.resolve().parent/spec['usd']).resolve())
 (a.out/'scene_config_used.yml').write_text(yaml.safe_dump(SC,sort_keys=False))
 report={'task':'ICL002','robot':'dual_franka','accepted':False,'robot_task_success':False,'independent_task_success':False,'instruction':SC['task']['instruction'],'status':'preflight','action_contract':'one_held_joint_target_per_observation_v1','limitations':['Unvalidated native Isaac pilot; DLS local IK is not a global collision planner.','Wrist extrinsics adapted to panda_hand; actual framing requires GPU image inspection.','Seven arm joints retained; action dimension 16 differs from X5 action dimension 14.']}
 report['franka_config']=common_snapshot
 report['table_appearance']=SC['table_appearance']
 report['speed_profile']=a.speed_profile
 report['timing']={'render_read_wall_s':0.,'observation_storage_wall_s':0.,'video_encode_wall_s':0.,'capture_count':0}
 def save():
  report['wall_elapsed_s']=time.perf_counter()-wall_started
  (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
 from icl010_asset_paths import resolve_assets
 asset_root,a.franka_usd,missing,candidates=resolve_assets(SC,REPO,a.asset_root,a.franka_usd)
 os.environ['ROBODOJO_ASSET_ROOT']=str(asset_root.resolve())
 required=[asset_root/'Robots/franka/panda.urdf',HERE/'franka_curobo_reference.yml',REPO/'env/robot_manager/robot_config/franka.py',REPO/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit']+[Path(o['usd']) for o in SC['objects'].values()]
 required.extend(Path(o['usd']) for o in SC.get('distractors',[]))
 missing.extend(str(x) for x in required if not x.is_file())
 report['asset_resolution']={'root':str(asset_root),'franka_usd':str(a.franka_usd),'candidates':candidates}
 gpu=subprocess.run(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
 report['preflight']={'asset_root':str(asset_root),'franka_usd':str(a.franka_usd),'missing_files':missing,'gpu_available':gpu.returncode==0,'gpu_output':(gpu.stdout+gpu.stderr).strip(),'passed':not missing and gpu.returncode==0}
 if gpu.returncode==0 and float(gpu.stdout.strip())<12288:report['preflight'].update(passed=False,error='Requires at least 12 GiB free GPU memory')
 save();print(json.dumps(report['preflight'],indent=2),flush=True)
 if a.preflight:return 0 if report['preflight']['passed'] else 2
 if not report['preflight']['passed']:report['status']='blocked_preflight';save();return 2
 os.environ['TMPDIR']=str(a.out/'tmp');Path(os.environ['TMPDIR']).mkdir()
 os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION','0.0.0')
 app=None;captures={};modalities=None;observation_trace=None;video_index=None;records=None;cap={'frame':0};rc=1
 try:
  from t04_launch import launch_app
  app=launch_app(REPO,a.gpu,a.out/'kit.log',a.graphics_gpu)
  import numpy as np,torch,omni.usd
  import isaaclab.sim as sim_utils
  from isaaclab.assets import Articulation
  from isaacsim.core.prims import SingleRigidPrim
  from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Gf
  import transforms3d as t3d
  import env.global_configs as paths
  paths.ASSETS_PATH=str(asset_root)
  paths.OBJECTS_PATH=str(asset_root/'Object/RoboDojo')
  paths.ROBOTS_PATH=str(asset_root/'Robots')
  from env.robot_manager.robot_config.franka import get_robot_config
  sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT,device='cuda:0'))
  stage=omni.usd.get_context().get_stage()
  table_spawn=sim_utils.CuboidCfg
  if SC['table_appearance']['kind'] in ('pattern','wood'):
   from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCuboidCfg
   table_spawn=MeshCuboidCfg
  table_cfg=table_spawn(size=tuple(SC['table']['size']),collision_props=sim_utils.CollisionPropertiesCfg())
  table_cfg.func('/World/Table',table_cfg,translation=tuple(SC['table']['center']))
  from shared_runtime.official_environment import apply_table_color
  from isaacsim.core.prims import SingleXFormPrim
  if a.table_style=='clean':
   clean=next(x for x in SC['appearance']['table_styles'] if x['name']=='clean')
   report['table_visual']=apply_table_color(stage,'/World/Table',tuple(clean['rgb']),SingleXFormPrim('/World/Table'))
  else:
   from shared_runtime.table_appearance import apply_table_appearance
   report['table_visual']=apply_table_appearance(stage,'/World/Table',SC['table_appearance'],a.out)
  from env.scene_manager.objects.ground import Ground
  from env.scene_manager.objects.room import Room
  room_cfg=dict(SC['environment']['room']);room_usd=asset_root/room_cfg.pop('usd')
  room=Room('/World/Room',str(room_usd),room_cfg)
  ground_cfg=dict(SC['environment']['ground']);ground_size=ground_cfg.pop('env_spacing')
  ground=Ground('/World/Ground',ground_cfg,env_spacing=ground_size)
  light=SC['lights']['presets'][int(SC['lights']['active'])]
  light_cfg=sim_utils.DomeLightCfg(intensity=float(light['intensity']),color=tuple(float(c) for c in light.get('color_rgb',[1.,1.,1.])),texture_file=str(asset_root/light['texture']) if light.get('texture') else None)
  light_cfg.func('/World/Light',light_cfg)
  light_prim=stage.GetPrimAtPath('/World/Light')
  report['light_stage_readback']={'intensity':float(light_prim.GetAttribute('inputs:intensity').Get()),'color_rgb':list(light_prim.GetAttribute('inputs:color').Get())}
  if not np.allclose(report['light_stage_readback']['color_rgb'],light.get('color_rgb',[1.,1.,1.]),atol=1e-5):raise RuntimeError('Dome light color readback mismatch')
  arms={};home=ROB['rest_joints']
  robot_cfg=get_robot_config();robot_cfg.spawn.usd_path=str(a.franka_usd.resolve())
  initial_joints=dict(zip(ROB['arm_joint_names'],home))
  initial_joints.update({n:GRIP_OPEN for n in ROB['finger_joint_names']})
  for side,base in ROB['arms'].items():
   initial_joints=dict(zip(ROB['arm_joint_names'],base.get('initial_joint_pos',home)))
   initial_joints.update({n:GRIP_OPEN for n in ROB['finger_joint_names']})
   arms[side]=Articulation(robot_cfg.replace(prim_path='/World/Robot_'+side,init_state=robot_cfg.init_state.replace(pos=tuple(base['base_pos']),rot=tuple(base['base_quat_wxyz']),joint_pos=initial_joints)))
  from icl010_camera_stand import spawn_camera_stand
  report['camera_stand']=spawn_camera_stand(stage,sim_utils,SC['camera_stand'],common['cameras']['head'])
  bodies={};destination={}
  from env.scene_manager.objects.rigid import RigidObject
  from env.scene_manager.objects.geometry import GeometryObject
  fixtures={}
  for name,spec in SC['objects'].items():
   cls=RigidObject if name=='mug0' else GeometryObject
   physics=dict(spec['physics']);physics['collision']=True
   converted=HERE/'assets'/f'{name}.usd';converted.parent.mkdir(exist_ok=True)
   if not converted.exists():Usd.Stage.Open(spec['usd']).Flatten().Export(str(converted))
   spec['source_usdz']=spec['usd'];spec['usd']=str(converted)
   obj=cls(prim_path='/World/envs/env_0/Task/'+name+'/'+('mug_2_0' if name=='mug0' else 'cup_holder_0_0'),usd_path=spec['usd'],inst_config={'physics':physics,'visual':({'color':[.92,.92,.92]} if name=='mug0' else {})},env_origin=[0.,0.,0.],default_pos=tuple(spec['pos']),default_ori=tuple(spec['quat']),scale=(1.,1.,1.))
   if name=='mug0':bodies[name]=obj
   else:fixtures[name]=obj

  clutter_bodies={}
  if SC.get('distractors'):
   from env.scene_manager.objects.rigid import RigidObject
   for spec in SC['distractors']:
    category=spec['category'];theta=math.radians(spec['yaw_deg'])/2
    clutter_bodies[spec['name']]=RigidObject(prim_path=f'/World/Rigid/{category}/{category}_0_0',usd_path=spec['usd'],inst_config={'visual':{'color':spec.get('visual_color_rgb')},'physics':{'type':'rigid','mass':float(spec['mass_kg']),'static_friction':.6,'dynamic_friction':.5,'restitution':.05}},env_origin=[0.,0.,0.],default_pos=(*spec['pos_xy_m'],spec['initial_z_m']),default_ori=(math.cos(theta),0.,0.,math.sin(theta)),scale=tuple(spec['scale']))
  from icl010_clutter import ClutterGuard
  clutter_guard=ClutterGuard(SC.get('distractors',[]),clutter_bodies)
  report['clutter_validation']=clutter_guard.report
  report['collection_plan']=SC.get('collection_plan')
  # Physical Franka finger pad contact material.
  grasp_cfg=SC.get('grasp',{})
  pad_material=UsdShade.Material.Define(stage,'/World/Materials/FrankaFingerPads')
  pad_api=UsdPhysics.MaterialAPI.Apply(pad_material.GetPrim())
  pad_api.CreateStaticFrictionAttr(float(grasp_cfg.get('pad_static_friction',1.5)))
  pad_api.CreateDynamicFrictionAttr(float(grasp_cfg.get('pad_dynamic_friction',1.2)))
  pad_api.CreateRestitutionAttr(0.)
  PhysxSchema.PhysxMaterialAPI.Apply(pad_material.GetPrim()).CreateFrictionCombineModeAttr('max')
  for side in arms:
   for finger in ('panda_leftfinger','panda_rightfinger'):
    prim=stage.GetPrimAtPath(f'/World/Robot_{side}/{finger}')
    if not prim.IsValid():raise RuntimeError('Missing Franka finger rigid body: '+str(prim.GetPath()))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad_material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
  report['grasp_policy']={'method':'physical_finger_contacts','artificial_attachment':False,'pad_static_friction':float(grasp_cfg.get('pad_static_friction',1.5)),'pad_dynamic_friction':float(grasp_cfg.get('pad_dynamic_friction',1.2)),'friction_combine':'max','candidate_policy':'forefoot_sidewall_with_low_lift_probe'}
  sim.reset()
  for b in list(bodies.values())+list(clutter_bodies.values()):
   if hasattr(b,"initialize"):b.initialize()
  def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
  ai=[arms['left'].joint_names.index(n) for n in ROB['arm_joint_names']]
  gi=[arms['left'].joint_names.index(n) for n in ROB['finger_joint_names']]
  bi={s:ar.body_names.index(ROB['tcp_parent_link']) for s,ar in arms.items()}
  for ar in arms.values():
   ar.write_joint_state_to_sim(ar.data.default_joint_pos.clone(),torch.zeros_like(ar.data.default_joint_pos))
   ar.set_joint_position_target(ar.data.default_joint_pos.clone())
  targets={n:ar.data.default_joint_pos.clone() for n,ar in arms.items()}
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
  RECORDING_FPS=int(CAM['fps'])
  from t04_action_clock import interval_steps, rounded_steps, trajectory_actions
  ACTION_STEPS=interval_steps(RECORDING_FPS,DT)
  report['action_contract']='one_held_joint_target_per_observation_v1'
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
  if a.preview_cameras:
   from icl010_camera_stand import preview_candidates
   report['camera_previews']=preview_candidates(stage,sim,rep,captures,read_rgb,SC,common,a.out,arms=arms,shoes=bodies)
   for camera in captures.values():camera['writer'].close()
   captures.clear();report['status']='preview_completed';rc=0;save();return 0
  from icl010_parquet import SynchronizedParquet
  modalities=SynchronizedParquet(a.out,{n:c['resolution'] for n,c in captures.items()},
      {n:[ar.joint_names[i] for i in ai+gi] for n,ar in arms.items()},fps=RECORDING_FPS,tcp_offset_m=TCP)
  from icl010_observation_trace import ObservationTrace
  class NoTrace:
   def observation(self,*args):pass
   def control(self,*args):pass
   def close(self):pass
  observation_trace=NoTrace()
  modalities.metadata['physics_dt_s']=DT
  report['recording_format']='project_shared_parquet_five_camera_v1'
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
  cap={'frame':0}
  report.update(camera_frame_index='video_frames.jsonl',video_fps=RECORDING_FPS,physics_dt_s=DT,
      camera_scheduling='按物理时间调度，五路 RGB/深度及双臂状态在同一物理步采样；共用 frame_idx')
  records=(a.out/'state.jsonl').open('w')
  def capture_observation():
   nonlocal last_rgb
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
   video_index.write(json.dumps({'frame':cap['frame'],'step':steps,'time_s':steps*DT})+'\n')
   report['timing']['video_encode_wall_s']+=time.perf_counter()-encode_started
   report['timing']['capture_count']+=1
   cap['frame']+=1;last_rgb=frames['cam_head']
   clutter_guard.check(bodies)
  def step(intervals=1):
   nonlocal steps
   for _ in range(intervals):
    for _ in range(ACTION_STEPS):
     for side,ar in arms.items():ar.set_joint_position_target(targets[side]);ar.write_data_to_sim()
     observation_trace.control((steps+1)*DT,{side:array(t[0])[ai+gi] for side,t in targets.items()})
     sim.step(render=False)
     for ar in arms.values():ar.update(DT)
     steps+=1
     records.write(json.dumps({'step':steps,'time_s':steps*DT,'phase':phase,'arms_q':{s:array(ar.data.joint_pos[0]).tolist() for s,ar in arms.items()},'arms_target':{s:array(t[0]).tolist() for s,t in targets.items()},'objects':{s:array(b.get_world_pose()[0]).tolist() for s,b in bodies.items()},'clutter':{s:array(b.get_world_pose()[0]).tolist() for s,b in clutter_bodies.items()}})+'\n')
    capture_observation()
  def hold(seconds):step(math.ceil(seconds*RECORDING_FPS))
  def ee(side):
   ar=arms[side];idx=bi[side]
   pos=array(ar.data.body_link_pos_w[0,idx]);quat=array(ar.data.body_link_quat_w[0,idx])
   return pos,quat
  def set_grip(value,sides=None):
   for side in (sides or targets):targets[side][0,gi]=value
  import hashlib
  replay_files=['franka_config_input.yml','franka_config_used.yml','scene_config_used.yml']
  replay={'task':'ICL002','seed':a.seed,'episode_id':a.episode_id,'active_arm':common['robot']['single_arm'],'source_layout':SC['source_layout'],'layout':SC['objects'],'physics_dt_s':DT,'config_sha256':{name:hashlib.sha256((a.out/name).read_bytes()).hexdigest() for name in replay_files},'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'replay_validation':'configuration and action streams saved; replay execution not yet verified'}
  (a.out/'episode.json').write_text(json.dumps(replay,indent=2)+'\n')
  (a.out/'layout.json').write_text(json.dumps(SC['objects'],indent=2)+'\n')
  report['status']='running';save()
  capture_observation();hold(1)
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

  report['rack_planner_obstacles']=rack_obstacles
  planner=DualFrankaPlanner(ROB,asset_root,a.out,top,table_geometry=SC['table'],planner_options=SC['motion'],physics_dt_s=DT,obstacles=rack_obstacles)
  side=common['robot']['single_arm']
  mug=bodies['mug0'];geom=catalog();mg=geom['mugs'][str(SC['objects']['mug0']['category_idx'])]
  def pose_obj():
   p,q=mug.get_world_pose();return array(p),t3d.quaternions.quat2mat(array(q))
  def move_pose(tcp,r,name):
   nonlocal phase
   phase=name;print('[PHASE]',phase,flush=True)
   base=ROB['arms'][side];br=t3d.quaternions.quat2mat(base['base_quat_wxyz']);bp=np.array(base['base_pos'])
   hand=np.asarray(tcp)-r[:,2]*TCP
   goal=np.r_[br.T@(hand-bp),t3d.quaternions.mat2quat(br.T@r)].tolist()
   solver=planner.planners[side]
   result=solver.plan_path(array(arms[side].data.joint_pos[0])[ai].tolist(),goal,[0,0,0,1,0,0,0])
   report.setdefault('planner_goals',[]).append({'phase':name,'tcp_m':np.asarray(tcp).tolist(),'rotation':r.tolist(),'status':result['status']});save()
   if result['status']!='Success':raise RuntimeError('cuRobo failed '+name+': '+str(result.get('diagnostics')))
   actions=synchronized_actions({side:result['position']},RECORDING_FPS,dt=DT,time_scale=4.,minimum_seconds=1.2)[side]
   for q in actions:
    targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype);step()
   hold(.4)
   hp,hq=ee(side);actual_r=t3d.quaternions.quat2mat(hq)
   error=float(np.linalg.norm(hp+actual_r[:,2]*TCP-tcp))
   report.setdefault('moves',[]).append({'phase':name,'tcp_error_m':error});save()
   if error>.015:raise RuntimeError(f'{name}: TCP tracking error {error:.4f}m')
  p0,r0=pose_obj()
  # Single-wall pinch: one Franka finger enters the cup, the other stays outside.
  profile=min(mg['rim_grasps'],key=lambda p:abs(p['angle_rad']-np.pi))
  grasp=np.array(profile['grasp_local_m']);gp=p0+r0@grasp
  jaw=r0@np.array([np.cos(profile['angle_rad']),np.sin(profile['angle_rad']),0.])
  down=np.array([0.,0.,-1.]);tool=np.column_stack([np.cross(jaw,down),jaw,down])
  move_pose(gp+np.array([0,0,.13]),tool,'pregrasp')
  move_pose(gp,tool,'descend_wall_pinch')
  set_grip(0.,[side]);phase='close';hold(1.)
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
  hook=max(hooks,key=lambda h:h['position_m'][2]);axis=np.array(hook['axis']);axis/=np.linalg.norm(axis)
  vertical=np.array([0.,0.,1.]);up=vertical-axis*np.dot(axis,vertical);up/=np.linalg.norm(up)
  normal=axis.copy()
  toward=np.array(ROB['arms'][side]['base_pos'])-mp
  if np.dot(np.cross(up,normal),toward)<0:normal=-normal
  target_r=np.column_stack([up,normal,np.cross(up,normal)])
  hole=np.array(mg['hole_center_local_m']);hook_p=np.array(hook['position_m'])
  report['target_hook']=hook
  def carry(hole_world,name):
   desired_p=np.asarray(hole_world)-target_r@hole
   desired_hr=target_r@relr.T
   desired_hp=desired_p-desired_hr@relp
   move_pose(desired_hp+desired_hr[:,2]*TCP,desired_hr,name)
   actual_p,actual_r=pose_obj()
   actual_hp,actual_hq=ee(side);actual_hr=t3d.quaternions.quat2mat(actual_hq)
   drift=float(np.linalg.norm(actual_hr.T@(actual_p-actual_hp)-relp))
   if drift>.025:raise RuntimeError(f'Held mug slipped {drift:.3f}m')
  # Search equivalent hole-plane normals and twist angles before executing carry.
  solver=planner.planners[side];base=ROB['arms'][side]
  br=t3d.quaternions.quat2mat(base['base_quat_wxyz']);bp=np.array(base['base_pos'])
  original_target=target_r.copy();chosen=None;report['carry_candidates']=[]
  from icl010_collision_audit import forward_kinematics
  kin=yaml.safe_load((closed_dir/'franka_curobo_used.yml').read_text())['robot_cfg']['kinematics']
  for sign in (1,-1):
   for twist in (0,30,-30,60,-60,90,-90):
    candidate=original_target.copy()
    if sign==-1:candidate=candidate@np.diag([1.,-1.,-1.])
    candidate=Rotation.from_rotvec(axis*np.deg2rad(twist)).as_matrix()@candidate
    q=array(arms[side].data.joint_pos[0])[ai].copy();states=[];ok=True
    waypoints=[mp+mr@hole+vertical*.08,hook_p+axis*.14+vertical*.06,hook_p+axis*.07+up*.002,hook_p+up*.002,hook_p-up*.003]
    for index,hw in enumerate(waypoints):
     desired_hr=candidate@relr.T;desired_hp=np.asarray(hw)-candidate@hole-desired_hr@relp
     goal=np.r_[br.T@(desired_hp-bp),t3d.quaternions.mat2quat(br.T@desired_hr)].tolist()
     result=solver.plan_path(q.tolist(),goal,[0,0,0,1,0,0,0])
     states.append({'stage':index,'status':result['status']})
     if result['status']!='Success':ok=False;break
     q=np.asarray(result['position'][-1])
    report['carry_candidates'].append({'normal_sign':sign,'twist_deg':twist,'stages':states});save()
    print('[CANDIDATE]',sign,twist,states,flush=True)
    if ok:chosen=candidate;break
   if chosen is not None:break
  if chosen is None:raise RuntimeError('No complete collision-checked carry/thread/seat route for either handle normal or seven twists')
  target_r=chosen
  carry(waypoints[0],'rotate_clear_of_rack')
  carry(waypoints[1],'orient_in_front')
  carry(waypoints[2],'align_handle')
  carry(waypoints[3],'thread_handle')
  carry(waypoints[4],'seat_handle')
  set_grip(GRIP_OPEN,[side]);phase='release';hold(1.)
  current_p,current_q=ee(side);current_r=t3d.quaternions.quat2mat(current_q)
  planner=open_planner
  retreated=False
  for direction in (-current_r[:,2]*.12,axis*.12,vertical*.12,axis*.08+vertical*.08):
   try:
    move_pose(current_p+current_r[:,2]*TCP+direction,current_r,'retreat')
    retreated=True;break
   except RuntimeError as exc:
    if not str(exc).startswith('cuRobo failed'):raise
    print('[RETREAT CANDIDATE]',exc,flush=True)
  if not retreated:raise RuntimeError('No collision-checked open-gripper retreat')
  before,_=pose_obj();phase='final_settle';hold(2.)
  final,fr=pose_obj();report['final_object_pose']={'position_m':final.tolist(),'rotation':fr.tolist()};speed=float(np.linalg.norm(array(mug.get_linear_velocity())))
  distance=float(np.linalg.norm(final+fr@hole-hook_p))
  success=bool(distance<.025 and final[2]>p0[2]+.045 and speed<.02 and np.linalg.norm(final-before)<.005)
  report.update(status='completed',robot_task_success=success,independent_task_success=success,accepted=success,evaluation={'success':success,'handle_hook_distance_m':distance,'speed_m_s':speed,'released':True})
  for name in captures:imageio.imwrite(a.out/f'final_{name}.png',read_rgb(name))
  rc=0 if success else 2

 except Exception as exc:
  report.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());traceback.print_exc();rc=1
 finally:
  for c in captures.values():
   try:c['writer'].close()
   except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
  if records:records.close()
  if video_index:video_index.close()
  if observation_trace:
   try:observation_trace.close()
   except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
  if modalities:
   try:report['data_validation']=modalities.close(cap['frame'],report['camera_videos'])
   except Exception as exc:report['data_validation']={'passed':False,'error':str(exc)};rc=1
  if captures:
   try:
    from shared_runtime.multi_camera_capture import validate_camera_videos
    report['camera_validation']={'passed':True,'decoded_frames':validate_camera_videos(a.out,report,cap['frame'],fps=CAM['fps'],include_third_person=True)}
   except Exception as exc:report['camera_validation']={'passed':False,'error':str(exc)};rc=1
  report['exit_code']=rc

  save()
  ready=a.out/'shutdown_ready.json'
  pending=a.out/'shutdown_ready.json.tmp'
  pending.write_text(json.dumps({'exit_code':rc,'all_managed_writers_closed':not bool(report.get('close_errors')),'report_saved':True})+'\n');pending.replace(ready)
  # RGB/depth and all writers were synchronously closed and checked above.
  # No asynchronous Replicator writer is in use; its orchestrator can otherwise wait indefinitely.
  if app:app.close(wait_for_replicator=False)
 return rc

if __name__=='__main__':raise SystemExit(main())
