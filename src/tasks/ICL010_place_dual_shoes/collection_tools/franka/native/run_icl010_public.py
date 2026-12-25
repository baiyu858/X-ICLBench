"""Dual Franka place_dual_shoes native RoboDojo/IsaacLab pilot.
Five-camera ICL053 recording structure, seven joints per arm. GPU validation required.
"""
import argparse,json,os,sys,subprocess,traceback,math,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=Path('/root/autodl-fs/ouziyi/workspace/RoboDojo')
SHARED=Path('/root/autodl-fs/ouziyi/workspace/robodojo')
sys.path.insert(0,str(HERE.parents[1]))
from franka_config import load_task_bundle,save_task_bundle,apply_scene_config,front_specs,physics_dt
sys.path[:0]=[str(HERE),str(SHARED),str(REPO)]

def main():
 wall_started=time.perf_counter()
 import yaml
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--preview-cameras',action='store_true')
 p.add_argument('--config',type=Path,default=HERE/'scene_icl010.yml')
 p.add_argument('--franka-config',type=Path,default=Path('/autodl-fs/data/kangning/franka_config/franka.yml'))
 p.add_argument('--franka-resources',type=Path)
 p.add_argument('--collection-profile',type=Path)
 p.add_argument('--table-style',default='clean',choices=['clean','red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue'])
 p.add_argument('--franka-usd',type=Path)
 p.add_argument('--asset-root',type=Path)
 p.add_argument('--gpu',type=int,default=1);p.add_argument('--graphics-gpu',type=int)
 p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',action='store_true')
 p.add_argument('--tracking-settle-seconds',type=float,default=8.)
 p.add_argument('--motion-backend',choices=['curobo','dls'])
 p.add_argument('--speed-profile',choices=['cautious','balanced','fast'],default='fast')
 p.add_argument('--tracking-stall-seconds',type=float,default=3.)
 a=p.parse_args()
 if not (math.isfinite(a.tracking_settle_seconds) and math.isfinite(a.tracking_stall_seconds) and a.tracking_settle_seconds>0 and a.tracking_stall_seconds>0):p.error('Tracking time budgets must be positive finite seconds')
 from icl010_output import create_output_directory
 requested_out=a.out.resolve();a.out=create_output_directory(requested_out)
 if a.out!=requested_out:print(f'[OUTPUT] Existing directory preserved: {requested_out}',flush=True)
 print(f'[OUTPUT] {a.out}',flush=True)
 bundle=load_task_bundle(a.franka_config,a.franka_resources)
 if a.collection_profile is not None:
  raw=a.collection_profile.resolve().read_bytes();profile=yaml.safe_load(raw)
  if profile.get('version')!=1:raise RuntimeError('Invalid frozen collection profile')
  bundle.update(collection_profile=profile,collection_profile_source=str(a.collection_profile.resolve()),collection_profile_sha256=hashlib.sha256(raw).hexdigest(),collection_profile_input=raw.decode('utf-8'))
 common=bundle['common']
 requested_scene=yaml.safe_load(a.config.read_text())
 from prepare_icl010_150 import validate_pickup_clearance
 validate_pickup_clearance(requested_scene)
 # Hardware initial pose is authoritative in the central franka.yml.
 DT=physics_dt(common);common_snapshot=save_task_bundle(a.out,bundle)
 print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
 SC=apply_scene_config(yaml.safe_load(a.config.read_text()),common);SC.setdefault('motion',{});SC['motion']['backend']=a.motion_backend or SC['motion'].get('backend','curobo');CAM=SC['cameras'];ROB=SC['robots'];ROB['urdf_path']=str(Path(common['_source']).parent/'robot_assets/franka/panda.urdf');TCP=ROB['tcp_offset_m'];GRIP_OPEN=float(ROB['gripper_open_m']);GRIP_CLOSE=float(ROB['gripper_close_m'])
 if not math.isclose(DT,float(bundle['collection_profile']['physics_dt_s']),abs_tol=1e-12) or int(CAM['fps'])!=int(bundle['collection_profile']['fps']):raise RuntimeError('Public collection clock differs from ICL010 scene')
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
 model_hashes={str(Path(spec['usd'])):hashlib.sha256(Path(spec['usd']).read_bytes()).hexdigest() for spec in SC['objects'].values()}
 model_hashes.update({str(Path(spec['usd'])):hashlib.sha256(Path(spec['usd']).read_bytes()).hexdigest() for spec in SC.get('distractors',[])})
 (a.out/'layout.json').write_text(json.dumps({'task':'ICL010','episode_id':a.episode_id,'seed':a.seed,'scene_config':SC,'model_sha256':model_hashes,'franka_config_sha256':common['_sha256'],'shared_resources_sha256':bundle['resources_sha256']},indent=2)+'\n')
 report={'task':'ICL010','robot':'dual_franka','accepted':False,'robot_task_success':False,'independent_task_success':False,'instruction':SC['task']['instruction'],'status':'preflight','action_contract':'one_held_joint_target_per_observation_v1','limitations':['Unvalidated native Isaac pilot; DLS local IK is not a global collision planner.','Wrist extrinsics adapted to panda_hand; actual framing requires GPU image inspection.','Seven arm joints retained; action dimension 16 differs from X5 action dimension 14.']}
 report['franka_config']=common_snapshot
 report['shared_resources']={'source':bundle['resources_source'],'sha256':bundle['resources_sha256']}
 report['public_collection_profile_sha256']=bundle['collection_profile_sha256']
 report['table_appearance']=SC['table_appearance']
 report['speed_profile']=a.speed_profile
 report['timing']={'render_read_wall_s':0.,'observation_storage_wall_s':0.,'video_encode_wall_s':0.,'capture_count':0}
 def save():
  report['wall_elapsed_s']=time.perf_counter()-wall_started
  (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
 from icl010_asset_paths import resolve_assets
 asset_root,a.franka_usd,missing,candidates=resolve_assets(SC,REPO,a.asset_root,a.franka_usd)
 os.environ['ROBODOJO_ASSET_ROOT']=str(asset_root.resolve())
 required=[Path(ROB['urdf_path']),HERE/'franka_curobo_reference.yml',REPO/'env/robot_manager/robot_config/franka.py',REPO/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit']+[Path(o['usd']) for o in SC['objects'].values()]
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
  public_light=light.get('color_name','white')
  expected_rgb=bundle['collection_profile']['lighting']['colors'][public_light]
  if any(abs(float(x)-float(y))>1e-6 for x,y in zip(light.get('color_rgb',[1.,1.,1.]),expected_rgb)):raise RuntimeError('Task light RGB differs from public collection profile')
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
  from icl010_shoebox import spawn as spawn_shoebox,planner_obstacles,containment
  table_top=float(SC['table']['center'][2])+float(SC['table']['size'][2])/2
  report['shoebox']=spawn_shoebox(stage,sim_utils,SC['shoebox'],table_top)
  SC['planner_only_obstacles']=planner_obstacles(SC['shoebox'],table_top)
  from icl010_camera_stand import spawn_camera_stand
  report['camera_stand']=spawn_camera_stand(stage,sim_utils,SC['camera_stand'],common['cameras']['head'])
  bodies={};destination={}
  for side,spec in SC['objects'].items():
   path='/World/Shoe_'+side
   q=t3d.quaternions.axangle2quat([0,0,1],math.radians(spec['yaw_deg']))
   spawn=sim_utils.UsdFileCfg(usd_path=spec['usd']);spawn.func(path,spawn,translation=tuple(spec['pos']),orientation=tuple(q))
   bodies[side]=SingleRigidPrim(path,name='shoe_'+side)
   theta=math.radians(spec['target_yaw_deg']);destination[side]={'position':spec['target_position'],'toe_direction':[math.cos(theta),math.sin(theta),0]}

  clutter_bodies={}
  if SC.get('distractors'):
   from shared_runtime.distractor_assets import load_distractor_catalog
   from shared_runtime.hard_scene_usd import spawn_distractor
   from icl010_clutter import VisualClutterPose
   catalog=load_distractor_catalog(bundle['resources']['hard_distractors']['catalog'])
   if catalog['sha256']!=SC['hard_randomization']['shared_asset_catalog_sha256']:
    raise RuntimeError('Frozen hard distractor catalog changed')
   assets={item['id']:item for item in catalog['assets']}
   for spec in SC['distractors']:
    category=spec['category'];asset=assets[spec['name']]
    if asset['resolved_path']!=spec['usd'] or asset['sha256']!=spec['asset_sha256']:
     raise RuntimeError('Frozen distractor asset changed: '+spec['name'])
    prim_path=f'/World/Rigid/{category}/{category}_0_0'
    spawn_distractor(stage,{'asset':asset,'prim_path':prim_path,
       'position_xyz_m':[ *spec['pos_xy_m'],spec['initial_z_m']],
       'yaw_deg':spec['yaw_deg'],'size_m':spec['extents_m'],
       'footprint_radius_m':spec['radius_xy_m'],'scale':1.})
    clutter_bodies[spec['name']]=VisualClutterPose(spec)
  from icl010_clutter import ClutterGuard
  clutter_guard=ClutterGuard(SC.get('distractors',[]),clutter_bodies)
  report['clutter_validation']=clutter_guard.report
  report['collection_plan']=SC.get('collection_plan')
  # Explicit pad friction, bound above instanced meshes without changing shared robot assets.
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
  for b in list(bodies.values())+list(clutter_bodies.values()):b.initialize()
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
  from t04_action_clock import rounded_steps, trajectory_actions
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
  from icl010_visibility import capture_head_visibility
  report['initial_head_visibility']=capture_head_visibility(rep,captures['cam_head']['product'],sim,SC,a.out)
  if not report['initial_head_visibility']['passed']:
   raise RuntimeError('Initial head camera does not show every shoe and distractor with 8 px border margin')
  if a.preview_cameras:
   from icl010_camera_stand import preview_candidates
   report['camera_previews']=preview_candidates(stage,sim,rep,captures,read_rgb,SC,common,a.out,arms=arms,shoes=bodies)
   for camera in captures.values():camera['writer'].close()
   captures.clear();report['status']='preview_completed';rc=0;save();return 0
  from icl010_parquet import SynchronizedParquet
  modalities=SynchronizedParquet(a.out,{n:c['resolution'] for n,c in captures.items()},
      {n:[ar.joint_names[i] for i in ai+gi] for n,ar in arms.items()},fps=RECORDING_FPS,tcp_offset_m=TCP,common=common)
  # The synchronized Parquet streams and five MP4 videos are the delivered data.
  # No HDF5 observation trace is created for this task.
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
  for name,(side,mount) in camera_mounts.items():
      if side:report['camera_videos'][name]['hand_to_camera']=mount.tolist()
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
   robots,camera_matrices=frame_state()
   modalities.append(steps*DT,robots,depths,camera_matrices)
   report['timing']['observation_storage_wall_s']+=time.perf_counter()-storage_started
   encode_started=time.perf_counter()
   for name,rgb in frames.items():
    captures[name]['writer'].append_data(rgb);report['camera_videos'][name]['frames']+=1
   video_index.write(json.dumps({'frame_idx':cap['frame'],'timestamp':steps*DT,'step':steps,
       'simulation_step':steps,'phase':phase,'cameras':list(captures)})+'\n')
   report['timing']['video_encode_wall_s']+=time.perf_counter()-encode_started
   report['timing']['capture_count']+=1
   cap['frame']+=1;last_rgb=frames['cam_head']
   try:clutter_guard.check(bodies)
   except RuntimeError:
    report['clutter_failure_phase']=phase
    raise
  def step(intervals=1):
   nonlocal steps
   for _ in range(intervals):
    next_frame_step=math.floor(cap['frame']/(RECORDING_FPS*DT)+.5)
    for _ in range(next_frame_step-steps):
     for side,ar in arms.items():ar.set_joint_position_target(targets[side]);ar.write_data_to_sim()
     sim.step(render=False)
     for ar in arms.values():ar.update(DT)
     steps+=1
     records.write(json.dumps({'step':steps,'time_s':steps*DT,'phase':phase,'arms_q':{s:array(ar.data.joint_pos[0]).tolist() for s,ar in arms.items()},'arms_target':{s:array(t[0]).tolist() for s,t in targets.items()},'shoes':{s:array(b.get_world_pose()[0]).tolist() for s,b in bodies.items()},'clutter':{s:array(b.get_world_pose()[0]).tolist() for s,b in clutter_bodies.items()}})+'\n')
    capture_observation()
  def hold(seconds):step(math.ceil(seconds*RECORDING_FPS))
  def ee(side):
   ar=arms[side];idx=bi[side]
   pos=array(ar.data.body_link_pos_w[0,idx]);quat=array(ar.data.body_link_quat_w[0,idx])
   return pos,quat
  def set_grip(value,sides=None):
   for side in (sides or targets):targets[side][0,gi]=value
  def move_dls(points,yaws,name,duration=1.5):
   nonlocal phase
   phase=name;print('[PHASE]',name,flush=True)
   starts={s:frame_state()[0][s]['ee_pose'][:3] for s in arms}
   count=math.ceil(duration*RECORDING_FPS)
   final_goals={}
   settle_frames=math.ceil(a.tracking_settle_seconds*RECORDING_FPS)
   stall_frames=math.ceil(a.tracking_stall_seconds*RECORDING_FPS)
   last_progress=count;best_error=float('inf');failure_reason='tracking_timeout'
   for k in range(count+settle_frames):
    a0=min(1,(k+1)/count);blend=a0*a0*(3-2*a0)
    errors=[]
    for side,ar in arms.items():
     goal_tcp=starts[side]*(1-blend)+np.asarray(points[side])*blend
     goal_rot=t3d.euler.euler2mat(math.pi,0,yaws[side]);goal_hand=goal_tcp-goal_rot[:,2]*TCP
     pos,quat=ee(side);current_rot=t3d.quaternions.quat2mat(quat)
     axis,angle=t3d.axangles.mat2axangle(goal_rot@current_rot.T)
     error=np.r_[goal_hand-pos,np.asarray(axis)*angle]
     errors.append((np.linalg.norm(error[:3]),abs(angle)))
     jac=array(ar.root_physx_view.get_jacobians()[0,bi[side]-1])[:,ai]
     dq=jac.T@np.linalg.solve(jac@jac.T+.05**2*np.eye(6),error)
     q=array(ar.data.joint_pos[0])[ai]+np.clip(dq,-.035,.035)
     bounds=array(ar.data.soft_joint_pos_limits[0])[ai]
     q=np.clip(q,bounds[:,0]+.001,bounds[:,1]-.001)
     targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype)
     final_goals[side]={'tcp':np.asarray(points[side]).tolist(),'yaw_rad':yaws[side]}
    step()
    # Judge convergence using the post-step measured hand pose, not the previous control tick.
    measured={};errors=[]
    for side in arms:
     pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
     actual_tcp=pos+rot[:,2]*TCP
     desired_rot=t3d.euler.euler2mat(math.pi,0,yaws[side])
     _,angle=t3d.axangles.mat2axangle(desired_rot@rot.T)
     expected_tcp=starts[side]*(1-blend)+np.asarray(points[side])*blend
     err=float(np.linalg.norm(expected_tcp-actual_tcp));angle=abs(float(angle))
     errors.append((err,angle))
     measured[side]={'tcp_world_m':actual_tcp.tolist(),'goal_tcp_world_m':expected_tcp.tolist(),'position_error_m':err,'angle_error_rad':angle}
    if k%RECORDING_FPS==0 or k==count+settle_frames-1:
     diag={'phase':phase,'elapsed_s':(k+1)/RECORDING_FPS,'tracking':measured}
     with (a.out/'tracking_progress.jsonl').open('a') as stream:stream.write(json.dumps(diag)+'\n')
     print('[TRACK] '+json.dumps(diag),flush=True)
    if k>=count:
     if all(pos<.008 and angle<.06 for pos,angle in errors):break
     score=max(pos+.15*angle for pos,angle in errors)
     if score<best_error-.001:best_error=score;last_progress=k
     if k-last_progress>=stall_frames:
      failure_reason='tracking_stalled';break
   if not all(pos<.008 and angle<.06 for pos,angle in errors):
    report['tracking_failure']={'phase':phase,'reason':failure_reason,'elapsed_s':(k+1)/RECORDING_FPS,'measured':measured,'position_tolerance_m':.008,'angle_tolerance_rad':.06}
    imageio.imwrite(a.out/'frames'/f'{phase}_failed.png',last_rgb)
    raise RuntimeError('Cartesian tracking failed at '+phase+' ('+failure_reason+'): '+str(errors))
   report.setdefault('moves',[]).append({'phase':phase,'goals':final_goals,'errors':errors,'elapsed_s':(k+1)/RECORDING_FPS})
   hold(.24)
  # Hold each synchronized target for one interval at the configured observation FPS.
  planner=None
  report['motion_backend']=SC['motion']['backend']
  report['planner_only_obstacles']=SC.get('planner_only_obstacles',[])
  report['shoe_asset_assignment']={side:spec['usd'] for side,spec in SC['objects'].items()}
  report['limitations'][0]='cuRobo plans self/table independently per arm; joint dual-arm and carried-shoe mesh planning pending' if SC['motion']['backend']=='curobo' else 'DLS local IK is not a global collision planner'
  def move(points,yaws,name,duration=1.5,active_sides=None):
   nonlocal phase
   if planner is None:return move_dls(points,yaws,name,duration)
   phase=name;print('[PHASE] '+phase+' backend=curobo',flush=True)
   move_started=time.perf_counter();start_step=steps;plan_started=time.perf_counter()
   paths=planner.plan({side:array(ar.data.joint_pos[0])[ai] for side,ar in arms.items() if active_sides is None or side in active_sides},points,yaws)
   planning_wall_s=time.perf_counter()-plan_started
   duration=minimum_duration(SC['motion'],name,duration)
   actions=synchronized_actions(paths,RECORDING_FPS,dt=DT,time_scale=float(SC['motion'].get('time_scale',4)),minimum_seconds=duration)
   for i in range(len(next(iter(actions.values())))):
    for side,values in actions.items():targets[side][0,ai]=torch.as_tensor(values[i],device=targets[side].device,dtype=targets[side].dtype)
    step()
   # Hold the planner endpoint rather than replacing its path with live differential IK.
   endpoint_pos_tolerance=float(SC['motion'].get('place_tracking_tolerance_m',.003)) if name.endswith('_place_inside_box') else .008
   endpoint_angle_tolerance=.03 if name.endswith('_place_inside_box') else .06
   for k in range(math.ceil(a.tracking_settle_seconds*RECORDING_FPS)):
    measured={}
    for side in paths:
     pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
     actual=pos+rot[:,2]*TCP;desired=t3d.euler.euler2mat(math.pi,0,yaws[side])
     _,angle=t3d.axangles.mat2axangle(desired@rot.T)
     measured[side]={'position_error_m':float(np.linalg.norm(np.asarray(points[side])-actual)),'angle_error_rad':abs(float(angle))}
    if all(x['position_error_m']<endpoint_pos_tolerance and x['angle_error_rad']<endpoint_angle_tolerance for x in measured.values()):break
    if k%RECORDING_FPS==0:print('[TRACK] '+json.dumps({'phase':phase,'backend':'curobo','tracking':measured}),flush=True)
    step()
   else:
    report['tracking_failure']={'phase':phase,'backend':'curobo','measured':measured}
    raise RuntimeError('cuRobo endpoint tracking failed: '+json.dumps(measured))
   hold(float(SC['motion'].get('post_move_hold_s',.3)))
   report.setdefault('moves',[]).append({'phase':phase,'backend':'curobo','tracking':measured,'observation_actions':len(next(iter(actions.values()))),'planning_wall_s':planning_wall_s,'wall_s':time.perf_counter()-move_started,'simulation_s':(steps-start_step)*DT,'minimum_duration_s':duration})
   save()
  def return_arm_home(side):
   nonlocal phase
   phase=side+'_return_home'
   print('[PHASE] '+phase+' backend=curobo',flush=True)
   goal=np.asarray(ROB['arms'][side]['initial_joint_pos'],dtype=float)
   start=array(arms[side].data.joint_pos[0])[ai]
   path=planner.plan_joint_home(side,start,goal)
   actions=synchronized_actions({side:path},RECORDING_FPS,dt=DT,
    time_scale=float(SC['motion'].get('time_scale',4)),minimum_seconds=2.0)[side]
   for values in actions:
    targets[side][0,ai]=torch.as_tensor(values,device=targets[side].device,dtype=targets[side].dtype)
    step()
   for _ in range(math.ceil(a.tracking_settle_seconds*RECORDING_FPS)):
    measured=array(arms[side].data.joint_pos[0])[ai]
    error=float(np.max(np.abs(measured-goal)))
    if error<.04:break
    step()
   else:raise RuntimeError(side+' failed to return to initial joint pose: max error '+str(error))
   hold(.3)
   report.setdefault('home_return',{})[side]={'passed':True,'target_joint_rad':goal.tolist(),
    'actual_joint_rad':measured.tolist(),'max_joint_error_rad':error,'observation_actions':len(actions)}
   report.setdefault('home_return_order',[]).append(side)
   print('[HOME] '+json.dumps({'side':side,'max_joint_error_rad':error}),flush=True)
   save()
  report['status']='running';save()
  capture_observation();hold(1)
  if clutter_bodies:
   # Shared hard distractors are static visual assets with no rigid-body velocity.
   if SC.get('collection_plan',{}).get('clean_hard_pose_pairing') is False:
    clutter_guard.random_layout_unrestricted=True
    clutter_guard.report['clearance_threshold_m']=None
    clutter_guard.report['scope']='No positive shoe-clutter initial clearance rule; non-interpenetrating layouts, shoe-pair separation and clutter displacement still checked'
   clutter_guard.start();clutter_guard.check(bodies)
   report['clutter_settled_positions_m']={n:p.tolist() for n,p in clutter_guard.reference.items()}
   for spec in SC['distractors']:
    old=np.array([*spec['pos_xy_m'],spec['initial_z_m']]);delta=clutter_guard.reference[spec['name']]-old
    spec['planner_box']['center_m']=(np.asarray(spec['planner_box']['center_m'])+delta).tolist()
  if SC['motion']['backend']=='curobo':
   from icl010_motion import DualFrankaPlanner,synchronized_actions
   top=float(SC['table']['center'][2])+float(SC['table']['size'][2])/2
   planner=DualFrankaPlanner(ROB,asset_root,a.out,top,table_geometry=SC['table'],planner_options=SC['motion'],physics_dt_s=DT,obstacles=SC.get('planner_only_obstacles',[]))
  for name in captures:imageio.imwrite(a.out/f'start_{name}.png',read_rgb(name))
  top=float(SC['table']['center'][2])+float(SC['table']['size'][2])/2
  candidates=SC.get('grasp',{}).get('candidates',[{'forward_m':.105,'tcp_height_m':.0312},{'forward_m':.11,'tcp_height_m':.0302},{'forward_m':.10,'tcp_height_m':.0292}])
  report['grasp_attempts']=[]
  for attempt_idx,candidate in enumerate(candidates):
   picks={};yaws={};z0={};initial_xy={}
   for side,b in bodies.items():
    pos,quat=b.get_world_pose();pos=array(pos);quat=array(quat)
    yaw=t3d.euler.quat2euler(quat)[2];yaws[side]=yaw;z0[side]=float(pos[2]);initial_xy[side]=pos[:2].copy()
    asset_id=SC['objects'][side].get('asset_id',side)
    lateral=float(SC.get('grasp',{}).get('lateral_offset_m_by_asset',{}).get(asset_id,0.))
    picks[side]=pos+np.array([math.cos(yaw),math.sin(yaw),0])*float(candidate['forward_m'])+np.array([-math.sin(yaw),math.cos(yaw),0])*lateral
    picks[side][2]=top+float(candidate['tcp_height_m'])
   attempt={'index':attempt_idx,'candidate':candidate,'initial_shoe_z_m':z0,'physical_probe':{}}
   report['grasp_attempts'].append(attempt)
   set_grip(GRIP_OPEN)
   move({s:[*v[:2],top+.25] for s,v in picks.items()},yaws,'dual_approach',2)
   move(picks,yaws,'dual_grasp',2.5)
   pushed={side:float(np.linalg.norm(array(body.get_world_pose()[0])[:2]-initial_xy[side])) for side,body in bodies.items()}
   attempt['descent_shift_m']=pushed
   if any(shift>.015 for shift in pushed.values()):
    attempt.update(passed=False,reason='shoe_pushed_during_descent')
    print('[GRASP RETRY] '+json.dumps(attempt),flush=True)
    move({side:[*array(body.get_world_pose()[0])[:2],top+.25] for side,body in bodies.items()},yaws,'pushed_shoe_retreat',2)
    hold(.8);continue
   phase='dual_close';set_grip(GRIP_CLOSE);hold(1.2)
   attempt['closed_fingers_m']={s:array(ar.data.joint_pos[0])[gi].tolist() for s,ar in arms.items()}
   imageio.imwrite(a.out/'frames'/f'grasp_{attempt_idx}_closed.png',last_rgb)
   probe_height=float(candidate['tcp_height_m'])+.06
   move({s:[*v[:2],top+probe_height] for s,v in picks.items()},yaws,'dual_grasp_probe',2)
   hold(.4)
   for side,b in bodies.items():
    pos,_=b.get_world_pose();lift=float(array(pos)[2]-z0[side])
    fingers=array(arms[side].data.joint_pos[0])[gi]
    attempt['physical_probe'][side]={'lift_height_m':lift,'measured_fingers_m':fingers.tolist(),'passed':bool(lift>=.03 and float(np.sum(fingers))>.004)}
   print('[GRASP PROBE] '+json.dumps(attempt),flush=True)
   imageio.imwrite(a.out/'frames'/f'grasp_{attempt_idx}_probe.png',last_rgb)
   if all(x['passed'] for x in attempt['physical_probe'].values()):
    attempt['passed']=True;break
   attempt['passed']=False
   # Release at low height, retreat, then remeasure the settled shoe poses for the next candidate.
   phase='grasp_retry_release';set_grip(GRIP_OPEN);hold(.8)
   move({s:[*v[:2],top+.25] for s,v in picks.items()},yaws,'grasp_retry_retreat',2)
   hold(.8)
  else:raise RuntimeError('Physical low-lift probe failed for all grasp candidates')
  move({s:[*v[:2],top+.17] for s,v in picks.items()},yaws,'dual_lift',3)
  hand_targets={};target_yaws={}
  for side,b in bodies.items():
   pos,quat=b.get_world_pose();pos=array(pos);quat=array(quat)
   lift=float(pos[2]-z0[side]);report.setdefault('grasp_checks',{})[side]={'lift_height_m':lift}
   if lift<.07:
    for name,body in bodies.items():
     measured_z=float(array(body.get_world_pose()[0])[2])
     report.setdefault('grasp_checks',{})[name]={'lift_height_m':measured_z-z0[name]}
    raise RuntimeError(side+' shoe failed physical lift check after successful low-lift probe')
   hp,hq=ee(side)
   from icl010_grasp_transform import placement_target
   hand_targets[side],target_yaws[side],diagnostic=placement_target(pos,quat,hp,hq,destination[side]['position'],math.radians(SC['objects'][side]['target_yaw_deg']),TCP,top+SC['shoebox']['floor_thickness_m'])
   report.setdefault('placement_transform',{})[side]=diagnostic
  imageio.imwrite(a.out/'frames/dual_lift.png',last_rgb)
  from icl010_rim_release import rim_safe_release
  kinematics=yaml.safe_load((a.out/'franka_curobo_used.yml').read_text())['robot_cfg']['kinematics']
  release_targets={}
  for side in arms:
   release_targets[side],release_info=rim_safe_release(hand_targets[side]+[0,0,.012],target_yaws[side],ROB,SC['shoebox'],top,kinematics,float(SC['motion'].get('rim_release_clearance_m',.008)))
   report.setdefault('rim_release',{})[side]=release_info
  save()
  # Left shoe, immediate direct return to configured home, then right shoe.
  for side in ('left','right'):
   if side=='right' and SC['motion'].get('high_carry_for_right_shoe',False):
    # Lift at the source before crossing above the already placed left shoe.
    move({side:[*picks[side][:2],top+.38]}, {side:target_yaws[side]},side+'_precarry_lift',1.2,active_sides=[side])
   carry_height=.38 if side=='right' and SC['motion'].get('high_carry_for_right_shoe',False) else .30
   move({side:[*hand_targets[side][:2],top+carry_height]}, {side:target_yaws[side]},side+'_orient_above_box',2,active_sides=[side])
   move({side:release_targets[side]}, {side:target_yaws[side]},side+'_place_inside_box',2,active_sides=[side])
   phase=side+'_release';set_grip(GRIP_OPEN,[side]);hold(.8)
   move({side:[*hand_targets[side][:2],top+.32]}, {side:target_yaws[side]},side+'_retreat_from_box',2,active_sides=[side])
   # The short upward retreat clears the shoebox rim; the next CuRobo path
   # goes straight to this arm's configured initial joints without a park pose.
   return_arm_home(side)
  report['home_return']['passed']=all(report['home_return'][s]['passed'] for s in ('left','right'))
  phase='final_settle';hold(1)
  from task_spec import evaluate
  actual={}
  for side,b in bodies.items():
   pos,quat=b.get_world_pose();rot=t3d.quaternions.quat2mat(array(quat))
   actual[side]={'position':array(pos).tolist(),'toe_direction':rot[:,0].tolist(),'up_direction':rot[:,2].tolist(),'rotation':rot.tolist()}
  speeds={side:float(np.linalg.norm(array(body.get_linear_velocity()))) for side,body in bodies.items()}
  report['final_linear_speed_m_s']=speeds
  evaluation=evaluate(actual,destination,position_tolerance=SC['task']['position_tolerance_m'],angle_tolerance_deg=SC['task']['toe_tolerance_deg'])
  report['shoebox_containment']=containment(actual,SC['shoebox'],top,{side:array(ar.data.joint_pos[0])[gi].tolist() for side,ar in arms.items()})
  evaluation['box_success']=report['shoebox_containment']['success']
  evaluation['static_success']=all(speed<.02 for speed in speeds.values())
  evaluation['clutter_success']=clutter_guard.report['passed']
  evaluation['home_success']=report['home_return']['passed']
  evaluation['success']=evaluation['success'] and evaluation['box_success'] and evaluation['static_success'] and evaluation['clutter_success'] and evaluation['home_success']
  report.update(evaluation=evaluation,robot_task_success=evaluation['success'],independent_task_success=evaluation['success'],status='completed')
  imageio.imwrite(a.out/'final.png',last_rgb)
  rc=0 if evaluation['success'] else 2
 except Exception as exc:
  report.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());traceback.print_exc();rc=1
 finally:
  for c in captures.values():
   try:c['writer'].close()
   except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
  if records:records.close()
  if video_index:video_index.close()
  if modalities:
   try:report['data_validation']=modalities.close(cap['frame'],report['camera_videos'])
   except Exception as exc:report['data_validation']={'passed':False,'error':str(exc)};rc=1
  report['frames']=cap['frame']
  if captures:
   try:
    from shared_runtime.multi_camera_capture import validate_camera_videos
    report['camera_validation']={'passed':True,'decoded_frames':validate_camera_videos(a.out,report,cap['frame'],fps=CAM['fps'],include_third_person=True)}
   except Exception as exc:report['camera_validation']={'passed':False,'error':str(exc)};rc=1
  report['exit_code']=rc
  report['episode_bundle']={'format':'five_mp4_plus_synchronized_parquet','hdf5':False,
      'passed':bool(report.get('data_validation',{}).get('passed') and report.get('camera_validation',{}).get('passed'))}
  save()
  if rc==0 and report['episode_bundle']['passed']:
   try:
    sys.path.insert(0,str(HERE.parents[1]/'ICL001_pick_place_block'))
    from validate_output import validate as validate_output
    report['independent_storage_validation']=validate_output(a.out)
    if not report['independent_storage_validation']['passed']:rc=2
   except Exception as exc:
    report['independent_storage_validation']={'passed':False,'error':f'{type(exc).__name__}: {exc}'};rc=1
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
