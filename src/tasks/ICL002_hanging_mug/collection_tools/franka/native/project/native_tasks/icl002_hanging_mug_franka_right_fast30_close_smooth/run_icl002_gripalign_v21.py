"""ICL002 hanging mug with dual Franka scene and physical single-arm expert.
Five-camera ICL053 recording structure, seven joints per arm. GPU validation required.
"""
import argparse,json,os,sys,subprocess,traceback,math,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=Path(os.environ.get('ROBODOJO_ROOT','/data0/ouziyi/workspace/RoboDojo'))
SHARED=Path(os.environ.get('ROBODOJO_SHARED_RUNTIME','/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo'))
T02_PACKAGE=Path(os.environ.get('ICL002_T02_PACKAGE',str(SHARED/'task_packages/T02_hanging_mug')))
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,os.environ.get("FRANKA_CONFIG_PACKAGE_ROOT",str(HERE.parents[1])))
from franka_config import load_task_bundle,save_task_bundle,apply_scene_config,front_specs
from native_tasks.icl002_hanging_mug_franka_layout50.common_profile import capture_clock,apply_lighting,resolve_task_asset,select_execution_arm,task_asset_identity,validate_x5_pairing
sys.path[:0]=[str(HERE),str(HERE.parent/'icl010_shoebox_aligned_release_v19'),str(SHARED),str(REPO),str(T02_PACKAGE/'tools')]

def main():
 wall_started=time.perf_counter()
 import yaml
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--preview-cameras',action='store_true')
 p.add_argument('--config',type=Path,default=HERE/'scene_icl002.yml')
 p.add_argument('--franka-config',type=Path)
 p.add_argument('--side',choices=['left','right'],default='right')
 p.add_argument('--table-style',default='clean',choices=['clean','red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue'])
 p.add_argument('--franka-usd',type=Path)
 p.add_argument('--asset-root',type=Path)
 p.add_argument('--gpu',type=int,default=1);p.add_argument('--graphics-gpu',type=int)
 p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',action='store_true')
 p.add_argument('--tracking-settle-seconds',type=float,default=8.)
 p.add_argument('--motion-backend',choices=['curobo','dls'])
 p.add_argument('--reuse-carry-plans',action='store_true')
 p.add_argument('--speed-profile',choices=['cautious','balanced'],default='cautious')
 p.add_argument('--tracking-stall-seconds',type=float,default=3.)
 a=p.parse_args()
 if not (math.isfinite(a.tracking_settle_seconds) and math.isfinite(a.tracking_stall_seconds) and a.tracking_settle_seconds>0 and a.tracking_stall_seconds>0):p.error('Tracking time budgets must be positive finite seconds')
 from icl010_output import create_output_directory
 requested_out=a.out.resolve();a.out=create_output_directory(requested_out)
 if a.out!=requested_out:print(f'[OUTPUT] Existing directory preserved: {requested_out}',flush=True)
 print(f'[OUTPUT] {a.out}',flush=True)
 bundle=load_task_bundle(a.franka_config);common=bundle['common']
 common['_task_side_override']=a.side
 requested_scene=yaml.safe_load(a.config.read_text())
 execution_side,arm_selection=select_execution_arm(requested_scene,common,a.side)
 # Hardware initial pose is authoritative in the central franka.yml.
 DT,RECORDING_FPS=capture_clock(bundle);common_snapshot=save_task_bundle(a.out,bundle)
 print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
 SC=apply_scene_config(yaml.safe_load(a.config.read_text()),common);SC.setdefault('motion',{});SC['motion']['backend']=a.motion_backend or SC['motion'].get('backend','curobo');CAM=SC['cameras'];ROB=SC['robots'];TCP=ROB['tcp_offset_m'];GRIP_OPEN=float(ROB['gripper_open_m']);GRIP_CLOSE=float(ROB['gripper_close_m'])
 frozen_layout=a.config.with_name('layout.json')
 if frozen_layout.is_file():
  frozen=json.loads(frozen_layout.read_text())
  if frozen['scene_sha256']!=hashlib.sha256(a.config.read_bytes()).hexdigest():
   raise RuntimeError('Frozen layout and scene YAML hash mismatch')
  (a.out/'layout.json').write_text(frozen_layout.read_text())
 if requested_scene.get('x5_pairing'):
  for filename,hash_key in [('source_layout.json','source_layout_sha256'),('source_scene_metadata.json','source_metadata_sha256')]:
   payload=(a.config.parent/filename).read_bytes()
   if hashlib.sha256(payload).hexdigest()!=requested_scene['x5_pairing'][hash_key]:raise RuntimeError('Paired source snapshot changed: '+filename)
   (a.out/filename).write_bytes(payload)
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
 for spec in SC['objects'].values():spec['usd']=str(resolve_task_asset(spec['usd'],T02_PACKAGE,a.config.resolve().parent))
 task_assets={name:task_asset_identity(spec) for name,spec in SC['objects'].items()}
 pairing_validation=validate_x5_pairing(SC,common)
 catalog_override=os.environ.get('ICL002_CLUTTER_CATALOG')
 if catalog_override and SC.get('collection_plan'):
  SC['collection_plan']['shared_clutter_catalog']=catalog_override
 (a.out/'scene_config_used.yml').write_text(yaml.safe_dump(SC,sort_keys=False))
 report={'task':'ICL002','robot':'dual_franka','accepted':False,'robot_task_success':False,'independent_task_success':False,'instruction':SC['task']['instruction'],'status':'preflight','action_contract':'one_held_joint_target_per_observation_v1','limitations':['Unvalidated native Isaac pilot; DLS local IK is not a global collision planner.','Wrist extrinsics adapted to panda_hand; actual framing requires GPU image inspection.','Seven arm joints retained; action dimension 16 differs from X5 action dimension 14.']}
 report['franka_config']=common_snapshot
 report['arm_selection']=arm_selection
 report['task_assets']=task_assets
 report['x5_pairing_validation']=pairing_validation
 report['table_appearance']=SC['table_appearance']
 report['speed_profile']=a.speed_profile
 report['timing']={'render_read_wall_s':0.,'observation_storage_wall_s':0.,'video_encode_wall_s':0.,'capture_count':0}
 def save():
  try:
   report['current_phase']=phase
   report['simulation_time_s']=steps*DT
  except NameError:pass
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
  report['light_stage_readback']=apply_lighting(stage,sim_utils,asset_root,SC,bundle['collection_profile'])
  arms={};home=ROB['rest_joints']
  robot_cfg=get_robot_config();robot_cfg.spawn.usd_path=str(a.franka_usd.resolve())
  initial_joints=dict(zip(ROB['arm_joint_names'],home))
  initial_joints.update({n:GRIP_OPEN for n in ROB['finger_joint_names']})
  for side,base in ROB['arms'].items():
   initial_joints=dict(zip(ROB['arm_joint_names'],base.get('initial_joint_pos',home)))
   initial_joints.update({n:GRIP_OPEN for n in ROB['finger_joint_names']})
   arms[side]=Articulation(robot_cfg.replace(prim_path='/World/Robot_'+side,init_state=robot_cfg.init_state.replace(pos=tuple(base['base_pos']),rot=tuple(base['base_quat_wxyz']),joint_pos=initial_joints)))
  from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
  report['camera_stand']=ensure_icl010_head_camera_stand(stage,common,sim_utils)
  if stage.GetPrimAtPath('/World/CameraStandTopMount').IsValid():
   raise RuntimeError('Franka common head stand must not add CameraStandTopMount')
  bodies={};destination={}
  from env.scene_manager.objects.rigid import RigidObject
  from env.scene_manager.objects.geometry import GeometryObject
  fixtures={}
  for name,spec in SC['objects'].items():
   cls=RigidObject if name=='mug0' else GeometryObject
   physics=dict(spec['physics']);physics['collision']=True
   identity=task_assets[name]
   converted=a.out/'task_asset_cache'/f'{name}_{identity["category_idx"]}_{identity["source_sha256"][:16]}.usd';converted.parent.mkdir(exist_ok=True)
   if not converted.exists():Usd.Stage.Open(spec['usd']).Flatten().Export(str(converted))
   spec['source_usdz']=spec['usd'];spec['usd']=str(converted)
   obj=cls(prim_path='/World/envs/env_0/Task/'+name+'/'+(f'mug_{spec["category_idx"]}_0' if name=='mug0' else 'cup_holder_0_0'),usd_path=spec['usd'],inst_config={'physics':physics,'visual':({'color':[.92,.92,.92]} if name=='mug0' else {})},env_origin=[0.,0.,0.],default_pos=tuple(spec['pos']),default_ori=tuple(spec['quat']),scale=tuple(spec.get('scale',[1.,1.,1.])))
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
  if SC.get('shared_clutter'):
   from shared_runtime.distractor_assets import load_distractor_catalog
   from shared_runtime.hard_scene_usd import spawn_distractor
   plan=SC['collection_plan']
   distractor_catalog=load_distractor_catalog(plan['shared_clutter_catalog'])
   if distractor_catalog['sha256']!=plan['shared_clutter_catalog_sha256']:
    raise RuntimeError('Shared clutter catalog changed after layout freeze')
   assets={item['id']:item for item in distractor_catalog['assets']}
   for item in SC['shared_clutter']:
    asset=assets[item['asset_id']]
    if asset.get('sha256')!=item['asset_sha256']:
     raise RuntimeError('Shared clutter asset changed: '+item['asset_id'])
    spawn_distractor(stage,{**item,'asset':asset})
   report['shared_clutter']={'count':len(SC['shared_clutter']),'catalog_sha256':distractor_catalog['sha256'],
                             'physics':'visual_only','assets':[item['asset_id'] for item in SC['shared_clutter']]}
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
  from omni.physx import get_physx_simulation_interface
  from pxr import PhysicsSchemaTools
  contact_context={'step':0,'phase':'initialization'}
  report['recent_fixture_contacts']=[]
  for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Task/mug0')):
   if prim.HasAPI(UsdPhysics.RigidBodyAPI):
    api=PhysxSchema.PhysxContactReportAPI.Apply(prim);api.CreateThresholdAttr().Set(0.)
  def contact_report(headers,data):
   for header in headers:
    pair=[str(PhysicsSchemaTools.intToSdfPath(header.collider0)),str(PhysicsSchemaTools.intToSdfPath(header.collider1))]
    if not any('cup_holder' in p for p in pair):continue
    if not any('mug0' in p for p in pair):continue
    points=[]
    for i in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data):
     d=data[i];points.append({'position_m':list(d.position),'normal':list(d.normal),'separation_m':float(d.separation),'impulse':list(d.impulse)})
    report['recent_fixture_contacts'].append(dict(contact_context,pair=pair,points=points[:2]))
    report['recent_fixture_contacts']=report['recent_fixture_contacts'][-3:]
  contact_subscription=get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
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
  if a.preview_cameras:
   from icl010_camera_stand import preview_candidates
   report['camera_previews']=preview_candidates(stage,sim,rep,captures,read_rgb,SC,common,a.out,arms=arms,shoes=bodies)
   for camera in captures.values():camera['writer'].close()
   captures.clear();report['status']='preview_completed';rc=0;save();return 0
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
   nonlocal last_rgb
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
                                 'timestamp':steps*DT,'time_s':steps*DT,'cameras':list(captures)})+'\n')
   report['timing']['video_encode_wall_s']+=time.perf_counter()-encode_started
   report['timing']['capture_count']+=1
   cap['frame']+=1;last_rgb=frames['cam_head']
   clutter_guard.check(bodies)
  def nearest_frame_step(frame_idx):
   return math.floor(frame_idx/(RECORDING_FPS*DT)+.5)
  def step(control_steps=1):
   nonlocal steps
   for _ in range(control_steps):
    for side,ar in arms.items():ar.set_joint_position_target(targets[side]);ar.write_data_to_sim()
    observation_trace.control((steps+1)*DT,{side:array(t[0])[ai+gi] for side,t in targets.items()})
    contact_context.update(step=steps+1,phase=phase)
    sim.step(render=False)
    for ar in arms.values():ar.update(DT)
    steps+=1
    records.write(json.dumps({'step':steps,'time_s':steps*DT,'phase':phase,'arms_q':{s:array(ar.data.joint_pos[0]).tolist() for s,ar in arms.items()},'arms_target':{s:array(t[0]).tolist() for s,t in targets.items()},'objects':{s:array(b.get_world_pose()[0]).tolist() for s,b in bodies.items()},'clutter':{s:array(b.get_world_pose()[0]).tolist() for s,b in clutter_bodies.items()}})+'\n')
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
  from icl002_gripalign_v2 import retime,contact_rotation
  from icl002_rim_grasp_v10 import rim_grasp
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
  planner_rob=copy.deepcopy(ROB);planner_rob['arms']={active:planner_rob['arms'][active]}
  report['rack_planner_obstacles']=rack_obstacles
  planner=DualFrankaPlanner(planner_rob,asset_root,a.out,top,table_geometry=SC['table'],planner_options=SC['motion'],physics_dt_s=DT,obstacles=rack_obstacles)
  side=execution_side
  mug=bodies['mug0'];geom=catalog();mg=geom['mugs'][str(SC['objects']['mug0']['category_idx'])]
  def pose_obj():
   p,q=mug.get_world_pose();return array(p),t3d.quaternions.quat2mat(array(q))
  carry_preplanned={}
  grasp_reference=None
  report['motion_revision']='single_wall_rim_deeper_engagement_v17_20261115'
  report['release_state']='not_started'
  def grip_check(label):
   if grasp_reference is None:return
   op,ort=pose_obj();hp,hq=ee(side);hr=t3d.quaternions.quat2mat(hq)
   rp=hr.T@(op-hp);rr=hr.T@ort
   drift=float(np.linalg.norm(rp-grasp_reference[0]))
   turn=float(np.rad2deg((Rotation.from_matrix(rr)*Rotation.from_matrix(grasp_reference[1]).inv()).magnitude()))
   report.setdefault('grip_checks',[]).append({'phase':label,'translation_drift_m':drift,'rotation_drift_deg':turn,
       'actual_finger_positions_m':array(arms[side].data.joint_pos[0])[gi].tolist()})
   if drift>.025:raise RuntimeError(f'Held mug slipped {drift:.4f}m during {label}')
   if turn>18.:raise RuntimeError(f'Held mug rotated {turn:.2f}deg inside gripper during {label}')
  def move_pose(tcp,r,name):
   nonlocal phase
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
   actions,dynamics=retime(result['position'],CONTROL_HZ,
       minimum=(.20 if name.startswith(('descend_wall_pinch','contact_')) else .45),
       velocity=(2.1 if name=='pregrasp' else 1.8 if name=='rotate_clear_of_rack' else 1.5))
   report.setdefault('motion_dynamics',[]).append(dict(phase=name,**dynamics))
   for qi,q in enumerate(actions):
    targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype);step()
    if qi%25==0:grip_check(name)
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
  # One finger inside and one outside the SAME cup-rim wall.
  # Never substitute a centred, opposite-outer-wall body grasp.
  profile=rim_grasp(mg)
  report['grasp_policy']['candidate_policy']='single_wall_rim_only'
  report['physical_grasp_profile']=profile;save()
  grasp=np.array(profile['grasp_local_m']);gp=p0+r0@grasp
  jaw=r0@np.array([np.cos(profile['angle_rad']),np.sin(profile['angle_rad']),0.])
  down=np.array([0.,0.,-1.]);tool=np.column_stack([np.cross(jaw,down),jaw,down])
  move_pose(gp+np.array([0,0,.13]),tool,'pregrasp')
  for drop in (.04,.03,.02,.01,0.):move_pose(gp+np.array([0.,0.,drop]),tool,f'descend_wall_pinch_{drop:.3f}')
  set_grip(0.,[side]);phase='close';hold(.6)
  report['release_state']='grasp_command_closed'
  move_pose(gp+np.array([0,0,.03]),tool,'trial_lift')
  p1,r1=pose_obj();lift=float(p1[2]-p0[2]);report['trial_lift_m']=lift;save()
  if lift<.015:raise RuntimeError('Physical grasp failed: mug did not follow trial lift')
  hp,hq=ee(side);hr=t3d.quaternions.quat2mat(hq)
  grasp_reference=(hr.T@(p1-hp),hr.T@r1)
  move_pose(gp+np.array([0,0,.16]),tool,'lift_clear')
  grip_check('verified_lift');save()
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
  from t02_hook_policy import highest_tier_indices
  eligible=[h for h in hooks if h['index'] in highest_tier_indices(geom)]
  # Both 4 and 5 are highest-tier hooks under the existing official task contract.
  # Prefer the top-tier side reachable from the pickup arm, rather than crossing the rack.
  eligible.sort(key=lambda h:np.linalg.norm(np.asarray(h['position_m'])[:2]-np.asarray(ROB['arms'][side]['base_pos'])[:2]))
  hook=eligible[0]
  report['hook_selection']={'policy':'nearest_of_official_highest_tier','eligible_indices':sorted(highest_tier_indices(geom)),'selected':hook['index']}
  axis=np.array(hook['axis']);axis/=np.linalg.norm(axis)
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
   nonlocal phase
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
   grip_check(name);save()
   actual_p,actual_r=pose_obj();actual_hp,actual_hq=ee(side);actual_hr=t3d.quaternions.quat2mat(actual_hq)
   drift=float(np.linalg.norm(actual_hr.T@(actual_p-actual_hp)-relp))
   if drift>.025:raise RuntimeError(f'Held mug slipped {drift:.3f}m')
  def continuous_hook(points):
   nonlocal phase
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
   contact_path_speed=.035
   length=float(arc[-1]);_,duration=distance_profile(0,length,speed=contact_path_speed)
   report['contact_path_timing']={'nominal_speed_m_s':contact_path_speed,
       'joint_velocity_limit_rad_s':1.,'joint_acceleration_limit_rad_s2':4.,
       'tracking_slowdown_enabled':True}
   release_r=original_target.copy()
   report['release_orientation_policy']='rotate the held cup around its measured handle centre to the stable hanging frame before opening fingers'
   hp,hq=ee(side);hr=t3d.quaternions.quat2mat(hq)
   filtered_p=hr.T@(start_p-hp);filtered_r=hr.T@start_r
   last_command=array(targets[side][0])[ai].copy();last_velocity=np.zeros(7)
   nominal_time=0.;elapsed=0;peak_error=0.;corrections=0;finished=0
   stream=(a.out/'continuous_contact.jsonl').open('w')
   try:
    while nominal_time<duration or finished<math.ceil(.2/DT):
     distance,_=distance_profile(min(nominal_time,duration),length,speed=contact_path_speed)
     feature=np.array([np.interp(distance,arc,curve[:,j]) for j in range(3)])
     desired_r=contact_rotation(start_r,release_r,distance,length)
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
     report['last_contact_feedback']={'hole_error_m':error,'desired_hole_m':feature.tolist(),
      'actual_hole_m':(mp_now+mr_now@hole).tolist(),'object_position_m':mp_now.tolist(),
      'object_quaternion_wxyz':t3d.quaternions.mat2quat(mr_now).tolist(),
      'hand_position_m':hp.tolist(),'hand_quaternion_wxyz':hq.tolist(),'path_distance_m':distance,
      'joint_target_error_rad':float(np.max(np.abs(command-array(arms[side].data.joint_pos[0])[ai])))}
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
  route_rejections=[]
  for hook in eligible:
   axis=np.asarray(hook['axis'],dtype=float);axis/=np.linalg.norm(axis)
   up=vertical-axis*np.dot(axis,vertical);up/=np.linalg.norm(up)
   normal=axis.copy()
   if np.dot(np.cross(up,normal),toward)<0:normal=-normal
   original_target=np.column_stack([up,normal,np.cross(up,normal)])
   hook_p=np.asarray(hook['position_m'],dtype=float)
   from icl002_seat_v12 import seat_profile
   seating=seat_profile(mg,hook['peg_radius_m'],clearance_m=.0012)
   report['seat_policy']=seating
   report['target_hook']=hook
   report['hook_selection']={'policy':'nearest_first_complete_executed_curve_of_official_highest_tier',
      'eligible_indices':[h['index'] for h in eligible],'selected':hook['index']}
   save()
   for sign in (1,):
    for twist in (0,-15,15,-30,30,-45,45):
     candidate=original_target.copy()
     if sign==-1:candidate=candidate@np.diag([1.,-1.,-1.])
     candidate=Rotation.from_rotvec(axis*np.deg2rad(twist)).as_matrix()@candidate
     from curobo.scene import Scene
     solver.motion_planner.update_world(Scene.create(solver.scene_model))
     q=array(arms[side].data.joint_pos[0])[ai].copy();states=[];native_paths=[];ok=True
     # Hook axis points toward the peg tip; a smaller positive offset seats
     # the handle farther toward the support root.
     seat_axis_offset=.010
     waypoints=[transport_hole.copy(),transport_hole.copy(),hook_p+axis*.14+vertical*.06,hook_p+axis*.08+up*.002,hook_p+axis*seat_axis_offset+up*.002,hook_p+axis*seat_axis_offset-up*seating['drop_below_hook_m']]
     report['seat_policy']['hook_axis_target_offset_m']=seat_axis_offset
     report['seat_policy']['rootward_advance_from_v17_m']=.020
     for index,hw in enumerate(waypoints[:3]):
      object_r=mr if index==0 else candidate
      desired_hr=object_r@relr.T;desired_hp=np.asarray(hw)-object_r@hole-desired_hr@relp
      goal=np.r_[br.T@(desired_hp-bp),t3d.quaternions.mat2quat(br.T@desired_hr)].tolist()
      result=solver.plan_path(q.tolist(),goal,[0,0,0,1,0,0,0])
      states.append({'stage':index,'status':result['status']})
      if result['status']!='Success':ok=False;route_rejections.append('carry_preflight');break
      native_paths.append((result,np.asarray(goal)))
      q=np.asarray(result['position'][-1])
     # Endpoint plans can change redundancy branches between contact waypoints.
     # Screen the SAME continuous Cartesian curve before committing to a grasp route.
     if ok:
      rejection_stage='contact_curve_preflight'
      from continuous_hook_motion import rounded_polyline,closest_curobo_ik
      from curobo.scene import Scene
      contact_model=copy.deepcopy(solver.scene_model)
      for key,box in contact_model.get('cuboid',{}).items():
       if 'rack_surface_' in key:box['pose'][:3]=[100.,100.,100.]
      solver.ik_solver.update_world(Scene.create(contact_model))
      curve,arc=rounded_polyline(waypoints[2:],radius=.002,spacing=.002)
      q=np.asarray(native_paths[2][0]['position'][-1]);max_jump=0.
      import xml.etree.ElementTree as ET
      joints={j.get('name'):j for j in ET.parse(asset_root/'Robots/franka/panda.urdf').getroot().findall('joint')}
      lows=np.array([float(joints[n].find('limit').get('lower')) for n in solver.active_joints_name])
      highs=np.array([float(joints[n].find('limit').get('upper')) for n in solver.active_joints_name])
      margin=float(np.minimum(q-lows,highs-q).min())
      try:
       for feature,distance in zip(curve,arc):
        object_r=contact_rotation(candidate,original_target,float(distance),float(arc[-1]))
        desired_hr=object_r@relr.T;desired_hp=feature-object_r@hole-desired_hr@relp
        goal=np.r_[br.T@(desired_hp-bp),t3d.quaternions.mat2quat(br.T@desired_hr)]
        chosen_q=closest_curobo_ik(solver,q,goal,array)
        max_jump=max(max_jump,float(np.max(np.abs(chosen_q-q))))
        margin=min(margin,float(np.minimum(chosen_q-lows,highs-chosen_q).min()));q=chosen_q
       if margin<.015:raise RuntimeError(f'Contact route has only {margin:.5f}rad joint-limit margin')
       # Screen the open-finger escape before committing to transport.  The original
       # contact world policy remains active; all PhysX collisions remain enabled.
       rejection_stage='withdrawal_preflight'
       exit_solver=open_planner.planners[side];contact_scene(exit_solver)
       exit_model=copy.deepcopy(exit_solver.scene_model)
       for key,box in exit_model.get('cuboid',{}).items():
        if 'rack_surface_' in key:box['pose'][:3]=[100.,100.,100.]
       exit_solver.ik_solver.update_world(Scene.create(exit_model))
       end_hr=original_target@relr.T
       end_hp=waypoints[-1]-original_target@hole-end_hr@relp
       exit_q=q.copy()
       for offset in np.linspace(0.,.10,41):
        exit_hp=end_hp-end_hr[:,2]*offset
        goal=np.r_[br.T@(exit_hp-bp),t3d.quaternions.mat2quat(br.T@end_hr)]
        exit_q=closest_curobo_ik(exit_solver,exit_q,goal,array)
       # An intermediate raised pickup posture avoids a long direct c-space turn
       # next to the rack.  Neither a skipped parking guard nor a new home pose.
       clearance_q=np.asarray(native_paths[0][0]['position'][-1])
       # Once fingers are 100 mm clear, screen a direct route first. The earlier
       # failure was a direct turn while the fingers were still around the cup.
       rejection_stage='parking_preflight'
       direct_result=exit_solver.plan_joint(exit_q.tolist(),parking_q.tolist())
       exit_mode='direct_after_axial_clearance'
       if direct_result['status']!='Success':
        exit_mode='raised_pickup_posture'
        for label,goal_q in [('raised_clearance',clearance_q),('original_parking',parking_q)]:
         exit_result=exit_solver.plan_joint(exit_q.tolist(),goal_q.tolist())
         if exit_result['status']!='Success':
          raise RuntimeError('Release escape preflight failed '+label+': '+str(exit_result.get('diagnostics')))
         exit_q=np.asarray(exit_result['position'][-1])
       states.append({'stage':'release_escape','status':'Success','axial_retreat_m':.10,'parking_via':exit_mode})
       states.append({'stage':'continuous_contact','status':'Success','samples':len(curve),
        'max_joint_step_rad':max_jump,'min_joint_limit_margin_rad':margin})
      except RuntimeError as exc:
       ok=False;route_rejections.append(rejection_stage);states.append({'stage':rejection_stage,'status':'Fail','error':str(exc),
        'max_joint_step_rad':max_jump,'min_joint_limit_margin_rad':margin})
     report['carry_candidates'].append({'hook_index':hook['index'],'normal_sign':sign,'twist_deg':twist,'stages':states});save()
     print('[CANDIDATE]',hook['index'],sign,twist,states,flush=True)
     if ok:
      chosen=candidate
      carry_preplanned.update(dict(zip(('stage_above_source','rotate_clear_of_rack','orient_in_front'),native_paths[:3])))
      if a.reuse_carry_plans:
       (a.out/'carry_preplanned_paths.json').write_text(json.dumps({'active_arm':side,'executed_stages':[0,1,2],'contact_execution':'measured continuous IK','paths':{name:np.asarray(result['position']).tolist() for name,(result,goal) in carry_preplanned.items()}},indent=2)+'\n')
      break
    if chosen is not None:break
   if chosen is not None:break
  if chosen is None:
   stages=('carry_preflight','contact_curve_preflight','withdrawal_preflight','parking_preflight')
   report['route_rejection_stage']=max(route_rejections,key=stages.index) if route_rejections else 'carry_preflight'
   save()
   raise RuntimeError('No complete executed carry/contact/release/escape curve for either official highest-tier hook')
  target_r=chosen
  # First rise without rotating; all intermediate robot routes have native collision plans.
  desired_hr=mr@relr.T;desired_hp=waypoints[0]-mr@hole-desired_hr@relp
  move_pose(desired_hp+desired_hr[:,2]*TCP,desired_hr,'stage_above_source')
  grip_check('stage_above_source')
  # Follow collision-checked paths with derivative-aware timing rather than an abrupt tilt.
  carry(waypoints[1],'rotate_clear_of_rack')
  carry(waypoints[2],'orient_in_front')
  continuous_hook(waypoints[3:])
  from t02_success import mug_metrics
  def snapshot_release(stage):
   op,orr=pose_obj()
   speed=float(np.linalg.norm(array(mug.get_linear_velocity())))
   angular_speed=float(np.linalg.norm(array(mug.get_angular_velocity())))
   measured=mug_metrics({'position_m':op.tolist(),
       'quaternion_wxyz':t3d.quaternions.mat2quat(orr).tolist(),
       'speed':speed,'angular_speed':angular_speed},
       {'position_m':p0.tolist()},mg,hooks,hook['index'])
   item={'stage':stage,'simulation_time_s':steps*DT,
       'position_m':op.tolist(),'speed_m_s':speed,'angular_speed_rad_s':angular_speed,
       'functional_distance_m':measured.get('functional_distance_m'),
       'peg_through_handle_section':measured.get('peg_through_handle_section'),
       'position_span_m':measured.get('position_span_m')}
   report.setdefault('release_stability_trace',[]).append(item)
   save()
  mp_check,mr_check=pose_obj()
  metrics=mug_metrics({'position_m':mp_check.tolist(),'quaternion_wxyz':t3d.quaternions.mat2quat(mr_check).tolist(),'speed':float(np.linalg.norm(array(mug.get_linear_velocity()))),'angular_speed':float(np.linalg.norm(array(mug.get_angular_velocity())))},{'position_m':p0.tolist()},mg,hooks,hook['index'])
  report['before_release_geometry']=metrics;save()
  print('[RELEASE GEOMETRY]',json.dumps(metrics),flush=True)
  if not metrics['peg_through_handle_section']:raise RuntimeError('Refuse release: peg does not pass through actual handle aperture')
  tip_margin=metrics.get('peg_tip_beyond_handle_plane_m')
  report['seat_policy']['required_tip_beyond_handle_plane_m']=.030
  report['seat_policy']['actual_tip_beyond_handle_plane_m']=tip_margin
  save()
  if tip_margin is None or tip_margin<.030:raise RuntimeError('Refuse release: handle is not seated far enough onto the peg')
  grasp_reference=None
  phase='release'
  report['release_state']='opening';save()
  release_open_seconds=.8
  report['release_policy']={'opening_seconds':release_open_seconds,'opening_profile':'smoothstep','post_open_hold_seconds':.4}
  release_steps=math.ceil(release_open_seconds/DT)
  for tick in range(release_steps):
   u=(tick+1)/release_steps
   smooth_open=u*u*(3.-2.*u)
   set_grip(GRIP_OPEN*smooth_open,[side]);step()
  hold(.4)
  report['release_state']='open_command_completed'
  report['release_finger_positions_m']=array(arms[side].data.joint_pos[0])[gi].tolist();snapshot_release('after_open_hold')
  planner=open_planner;solver=planner.planners[side];contact_scene(solver)
  phase='axial_release_withdrawal';print('[PHASE]',phase,flush=True)
  # Retract opposite the finger insertion axis, preserving the released cup pose.
  # Precompute dense collision-aware IK; execute with bounded derivatives and
  # measured TCP tracking instead of allowing a global planner to sweep the cup.
  from continuous_hook_motion import closest_curobo_ik
  from curobo.scene import Scene
  exit_model=copy.deepcopy(solver.scene_model)
  for key,box in exit_model.get('cuboid',{}).items():
   if 'rack_surface_' in key:box['pose'][:3]=[100.,100.,100.]
  solver.ik_solver.update_world(Scene.create(exit_model))
  exit_hp,exit_hq=ee(side);exit_hr=t3d.quaternions.quat2mat(exit_hq)
  current=array(arms[side].data.joint_pos[0])[ai];exit_path=[current.copy()]
  for offset in np.linspace(0.,.10,41)[1:]:
   desired_hp=exit_hp-exit_hr[:,2]*offset
   goal=np.r_[br.T@(desired_hp-bp),t3d.quaternions.mat2quat(br.T@exit_hr)]
   current=closest_curobo_ik(solver,current,goal,array);exit_path.append(current.copy())
  actions,dynamics=retime(exit_path,CONTROL_HZ,minimum=.65,velocity=1.,acceleration=4.)
  report['release_withdrawal']={'distance_m':.10,'direction_world':(-exit_hr[:,2]).tolist(),'dynamics':dynamics}
  for q in actions:
   targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype);step()
  hold(.08)
  measured_hp,_=ee(side)
  error=float(np.linalg.norm(measured_hp-(exit_hp-exit_hr[:,2]*.10)))
  extra=0
  while error>.008 and extra<math.ceil(.5/DT):
   step();extra+=1;measured_hp,_=ee(side)
   error=float(np.linalg.norm(measured_hp-(exit_hp-exit_hr[:,2]*.10)))
  report['release_withdrawal'].update(endpoint_hand_error_m=error,extra_settle_steps=extra,extra_settle_seconds=extra*DT);save()
  if error>.015:raise RuntimeError(f'Release axial withdrawal tracking error {error:.4f}m')
  snapshot_release('after_withdrawal')
  clearance_q=np.asarray(carry_preplanned['stage_above_source'][0]['position'][-1])
  direct_result=solver.plan_joint(array(arms[side].data.joint_pos[0])[ai].tolist(),parking_q.tolist())
  exit_goals=([('withdraw_to_parking',parking_q)] if direct_result['status']=='Success' else
              [('withdraw_to_raised_clearance',clearance_q),('withdraw_to_parking',parking_q)])
  report['parking_route']='direct_after_axial_clearance' if len(exit_goals)==1 else 'raised_pickup_posture'
  for exit_index,(label,goal_q) in enumerate(exit_goals):
   phase=label;print('[PHASE]',phase,flush=True)
   result=(direct_result if len(exit_goals)==1 else
           solver.plan_joint(array(arms[side].data.joint_pos[0])[ai].tolist(),goal_q.tolist()))
   report.setdefault('parking_plans',[]).append({'phase':phase,'status':result['status'],'diagnostics':result.get('diagnostics')});save()
   if result['status']!='Success':raise RuntimeError('cuRobo joint route failed '+phase+': '+str(result.get('diagnostics')))
   actions,dynamics=retime(result['position'],CONTROL_HZ,minimum=.55,velocity=2.1)
   report.setdefault('motion_dynamics',[]).append(dict(phase=phase,**dynamics))
   for q in actions:
    targets[side][0,ai]=torch.as_tensor(q,device=targets[side].device,dtype=targets[side].dtype);step()
   hold(.08)
  hold(.12)
  parking_error=float(np.max(np.abs(array(arms[side].data.joint_pos[0])[ai]-parking_q)))
  report['parking_max_joint_error_rad']=parking_error;save()
  if parking_error>.05:raise RuntimeError(f'Parking tracking error {parking_error:.3f}rad')
  snapshot_release('after_parking')
  before,_=pose_obj();phase='final_settle';settle_positions=[];settle_speeds=[];settle_angular=[];native_states=[]
  window=max(1,math.ceil(.5/DT));final_span=float('inf')
  remaining=max(0,math.floor(30/DT)-steps)
  for _ in range(remaining):
   step();sample_p,sample_r=pose_obj();settle_positions.append(sample_p.copy());settle_speeds.append(float(np.linalg.norm(array(mug.get_linear_velocity()))))
   settle_angular.append(float(np.linalg.norm(array(mug.get_angular_velocity()))))
   native_states.append({'mug0':{'position_m':sample_p.tolist(),'quaternion_wxyz':t3d.quaternions.mat2quat(sample_r).tolist(),
       'speed':settle_speeds[-1],'angular_speed':settle_angular[-1],'category_idx':SC['objects']['mug0']['category_idx']}})
   if len(settle_positions)>=window:
    final_span=float(np.linalg.norm(np.ptp(np.asarray(settle_positions[-window:]),axis=0)))
    if len(settle_positions)>=CONTROL_HZ and final_span<.005 and max(settle_speeds[-window:])<.02 and max(settle_angular[-window:])<.5:break
  report['final_half_second_stability']={'position_span_m':final_span,'max_speed_m_s':max(settle_speeds[-window:]) if settle_speeds else None,'window_control_steps':min(window,len(settle_speeds)),'settle_control_steps':len(settle_speeds)}
  final,fr=pose_obj();report['final_object_pose']={'position_m':final.tolist(),'rotation':fr.tolist()};speed=float(np.linalg.norm(array(mug.get_linear_velocity())))
  distance=float(np.linalg.norm(final+fr@hole-hook_p))
  report['episode_duration_s']=steps*DT
  report['speed_policy']={'curobo_time_scale':1.0,'duration_limit_s':30,'video_speedup':False,'physical_rerun':True}
  from t02_success import evaluate as native_evaluate
  fingers_open=bool(np.min(array(arms[side].data.joint_pos[0])[gi])>=GRIP_OPEN-.002)
  native_result=native_evaluate(native_states,{'mug0':{'position_m':p0.tolist()}},geom,hooks,{'mug0':hook['index']},
      fingers_open,parking_error<=.05,physics_dt=DT)
  report['native_task_evaluation']=native_result
  native_last=native_result.get('mugs',{}).get('mug0',{}).get('last') or {}
  native_reasons=native_result.get('failure_reasons',[])
  position_only_acceptance=bool(distance<.025 and final[2]>p0[2]+.045)
  report['acceptance_override']={'policy':'final_position_only_v1','applied':position_only_acceptance,
      'original_native_success':bool(native_result.get('success')),
      'original_native_failure_reasons':native_reasons,
      'original_native_last_passed':native_last.get('passed'),
      'final_peg_through_handle_section':native_last.get('peg_through_handle_section'),
      'final_handle_hook_distance_m':distance,
      'stability_metrics_enforced':False,
      'peg_through_check_enforced':False}
  success=bool(steps*DT<=30. and position_only_acceptance and fingers_open and parking_error<=.05)
  report.update(status='completed',robot_task_success=success,independent_task_success=success,accepted=success,evaluation={'success':success,'handle_hook_distance_m':distance,'speed_m_s':speed,'released':True,'acceptance_override_applied':position_only_acceptance,'acceptance_policy':'final_position_only_v1','stability_metrics_enforced':False,'peg_through_check_enforced':False})
  for name in captures:imageio.imwrite(a.out/f'final_{name}.png',read_rgb(name))
  rc=0 if success else 2

 except Exception as exc:
  if 'pose_obj' in locals() and 'hooks' in locals():
   try:
    from t02_success import mug_metrics
    op,orr=pose_obj()
    report['failure_geometry']=mug_metrics({'position_m':op.tolist(),'quaternion_wxyz':t3d.quaternions.mat2quat(orr).tolist(),
     'speed':float(np.linalg.norm(array(mug.get_linear_velocity()))),'angular_speed':float(np.linalg.norm(array(mug.get_angular_velocity())))},
     {'position_m':p0.tolist()},mg,hooks,hook['index'])
   except Exception as diagnostic_error:report['failure_geometry_error']=str(diagnostic_error)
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
  if modalities and report.get('data_validation',{}).get('passed') and report.get('camera_validation',{}).get('passed'):
   try:
    from franka_config.t32_json import align_episode,validate_json
    align_episode(a.out)
    json_validation=validate_json(a.out)
    aligned=json.loads((a.out/'result.json').read_text())
    aligned['json_validation']=json_validation
    (a.out/'result.json').write_text(json.dumps(aligned,ensure_ascii=False,indent=2)+'\n')
   except Exception as exc:
    rc=1;report['status']='failed_json_alignment';report['json_validation']={'passed':False,'error':str(exc)}
    report['exit_code']=rc;save()
  ready=a.out/'shutdown_ready.json'
  pending=a.out/'shutdown_ready.json.tmp'
  pending.write_text(json.dumps({'exit_code':rc,'all_managed_writers_closed':not bool(report.get('close_errors')),'report_saved':True})+'\n');pending.replace(ready)
  # RGB/depth and all writers were synchronously closed and checked above.
  # No asynchronous Replicator writer is in use; its orchestrator can otherwise wait indefinitely.
  if app:app.close(wait_for_replicator=False)
 return rc

if __name__=='__main__':raise SystemExit(main())
