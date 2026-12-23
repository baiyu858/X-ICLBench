"""ICL017 dual Franka scene with one physically finger-actuated food tong.

The nearer arm grasps a loose flat tong, then uses finger contact to close its
two hinged rails around one block and place the block in a plate.
"""
import argparse,json,os,sys,subprocess,traceback,math,time,hashlib
from copy import deepcopy
from pathlib import Path
HERE=Path(__file__).resolve().parent
from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths
from franka_config import load_task_bundle,save_task_bundle,apply_scene_config,front_specs,physics_dt
TASK = HERE.parents[2]
TASK_ASSETS=TASK/'assets'
ICL010_REFERENCE=TASK.parent/'ICL010_place_dual_shoes/collection_tools/franka/native'
sys.path.insert(0,str(TASK/'collection_tools/franka/native'))

class ToolDiagnosticComplete(Exception):
 pass

def main():
 wall_started=time.perf_counter()
 import yaml
 p=argparse.ArgumentParser(__doc__)
 p.add_argument('--config',type=Path)
 p.add_argument('--plan',type=Path)
 p.add_argument('--case',type=int)
 p.add_argument('--franka-config',type=Path,default=Path('/autodl-fs/data/kangning/franka_config/franka.yml'))
 p.add_argument('--table-style',default='clean',choices=['clean','red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue'])
 p.add_argument('--franka-usd',type=Path)
 p.add_argument('--asset-root',type=Path)
 p.add_argument('--gpu',type=int,default=1);p.add_argument('--graphics-gpu',type=int)
 p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
 p.add_argument('--hard',action='store_true');p.add_argument('--batch-seed',type=int,default=0)
 p.add_argument('--white-light',action='store_true',help='Use an untextured neutral white dome light')
 p.add_argument('--preview-only',action='store_true',help='Render the settled scene and exit before robot motion')
 p.add_argument('--stop-after-tool-open',action='store_true',help='Stop after measuring held-tool opening and stability')
 p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',action='store_true')
 p.add_argument('--tracking-settle-seconds',type=float,default=8.)
 p.add_argument('--motion-backend',choices=['curobo','dls'])
 p.add_argument('--speed-profile',choices=['cautious','balanced'],default='cautious')
 p.add_argument('--tracking-stall-seconds',type=float,default=3.)
 a=p.parse_args()
 row=None
 if a.plan:
  if a.case is None or a.config is not None or a.hard:
   p.error('The registered clean sample requires --case and --plan')
  plan,row=load_case(a.plan.resolve(),a.case,TASK)
  if hashlib.sha256(a.franka_config.read_bytes()).hexdigest()!=plan['franka_config_sha256']:
   p.error('The registered sample requires the frozen public Franka configuration')
  a.config=a.plan.resolve().with_name(row['config'])
  if hashlib.sha256(a.config.read_bytes()).hexdigest()!=row['config_sha256']:
   p.error('The registered sample scene changed')
  a.episode_id=a.case
  a.hard=row.get('split')=='hard'
  a.seed=row.get('seed',a.seed)
 elif a.config is None:
  p.error('Provide --config or a registered --case and --plan')
 REPO=runtime_paths()
 sys.path.insert(0,str(ICL010_REFERENCE))
 if not (math.isfinite(a.tracking_settle_seconds) and math.isfinite(a.tracking_stall_seconds) and a.tracking_settle_seconds>0 and a.tracking_stall_seconds>0):p.error('Tracking time budgets must be positive finite seconds')
 from icl010_output import create_output_directory
 requested_out=a.out.resolve();a.out=create_output_directory(requested_out)
 if a.out!=requested_out:print(f'[OUTPUT] Existing directory preserved: {requested_out}',flush=True)
 print(f'[OUTPUT] {a.out}',flush=True)
 bundle=load_task_bundle(config_path=a.franka_config)
 common=bundle['common']
 for side in ('left','right'):
  if side not in common['robot']['arms'] or 'initial_joint_pos' not in common['robot']['arms'][side]:
   raise ValueError(f'Missing robot.arms.{side}.initial_joint_pos in {a.franka_config}')
 DT=physics_dt(common);common_snapshot=save_task_bundle(a.out,bundle)
 print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
 SC=apply_scene_config(yaml.safe_load(a.config.read_text()),common);SC.setdefault('motion',{});SC['motion']['backend']=a.motion_backend or SC['motion'].get('backend','curobo');CAM=SC['cameras'];ROB=SC['robots'];TCP=ROB['tcp_offset_m'];GRIP_OPEN=float(ROB['gripper_open_m']);GRIP_CLOSE=float(ROB['gripper_close_m'])
 for group,key in (('objects','usd'),('reserve_objects','usd'),('receivers','visual_usd')):
  for spec in SC.get(group,{}).values():
   if spec.get(key,'').startswith('assets/'):
    spec[key]=str((TASK/spec[key]).resolve(strict=True))
 if a.white_light:
  SC['lights']['presets'][int(SC['lights']['active'])].update(name='neutral_white_dome',texture=None,color_rgb=[1.,1.,1.])
 flat_tongs=SC['tool']['mode']=='loose_flat_spring_joint_tongs'
 shared_red_tongs=str(SC['tool'].get('asset_variant','')).startswith('shared_red_food_tongs_articulated')
 grip_sleeves=SC['tool'].get('asset_variant')=='shared_red_food_tongs_articulated_grip'
 friction_only_grasp=bool(SC['tool'].get('friction_only_grasp',False))
 if friction_only_grasp and not (flat_tongs and shared_red_tongs and grip_sleeves):
  raise ValueError('Friction-only grasp requires the flat articulated red tongs with physical grip sleeves')
 tong_asset_name='red_food_tongs_articulated_friction.usda' if friction_only_grasp else 'red_food_tongs_articulated_grip.usda' if grip_sleeves else 'red_food_tongs_articulated.usda'
 if len(SC['tool']['placements'])==1:
  original_side,placement=next(iter(SC['tool']['placements'].items()))
  nearest=min(ROB['arms'],key=lambda side:math.dist(placement[:2],ROB['arms'][side]['base_pos'][:2]))
  for key in ('placements',):SC['tool'][key]={nearest:placement}
  for key in ('objects','receivers'):
   if len(SC[key])!=1:raise ValueError('Single-tool scene requires one object and one receiver')
   SC[key]={nearest:next(iter(SC[key].values()))}
  bias=SC['tool'].get('pickup_x_bias_m',{})
  if bias:SC['tool']['pickup_x_bias_m']={nearest:float(next(iter(bias.values())))}
  SC['tool']['selected_arm']=nearest
 active_sides=tuple(SC['tool']['placements'])
 from icl010_speed import configure_motion,minimum_duration
 SC['motion']=configure_motion(SC['motion'],a.speed_profile)
 from shared_runtime.table_appearance import sample_table_appearance,HARD_TABLE_STYLES
 SC['table_appearance']=sample_table_appearance(a.seed,{'styles':[a.table_style]}) if a.table_style!='clean' else {'style':'clean','kind':'clean','physics_modified':False}
 SC['future_hard_table_styles']=list(HARD_TABLE_STYLES)
 # Keep a candidate's fingertip clearance when the authoritative TCP convention changes.
 grasp_cfg=SC.get('grasp',{})
 reference_tcp=float(grasp_cfg.get('tcp_reference_m',TCP))
 for candidate in grasp_cfg.get('candidates',[]):candidate['tcp_height_m']=float(candidate['tcp_height_m'])+reference_tcp-TCP
 for spec in list(SC['objects'].values())+list(SC.get('reserve_objects',{}).values()):
  if 'tcp_height_m' in spec:spec['tcp_height_m']=float(spec['tcp_height_m'])+reference_tcp-TCP
 grasp_cfg['tcp_reference_m']=TCP
 SC.setdefault('workspace_policy',{})
 SC['workspace_policy']['table_front_y_m']=float(SC['table']['center'][1]-SC['table']['size'][1]/2)
 SC['workspace_policy']['table_top_z_m']=float(SC['table']['center'][2]+SC['table']['size'][2]/2)
 SC['workspace_policy']['table_source']=common['_source']
 SC['workspace_policy']['reason']='Table geometry comes from common configuration; waypoint heights are relative to its top'
 hard_plan=None
 if a.hard:
  if row and 'hard_scene' in row:
   hard_plan=deepcopy(row['hard_scene'])
  else:
   from shared_runtime.clutter_selection import clutter_config_for_episode
   from shared_runtime.hard_scene import sample_hard_scene
   catalog_info=bundle['resources']['hard_distractors']
   catalog_path=Path(catalog_info['catalog'])
   catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest()
   if catalog_sha256!=catalog_info['catalog_sha256']:
    raise ValueError('Shared repaired-material clutter catalog hash differs from resources.json')
   pool_path=HERE/'clutter_pool_material_v2.json'
   pool=json.loads(pool_path.read_text())
   if pool['catalog_sha256']!=catalog_sha256:
    raise ValueError('ICL017 clutter pool does not match the repaired-material catalog')
   (a.out/'clutter_pool_used.json').write_bytes(pool_path.read_bytes())
   (a.out/'clutter_catalog_used.json').write_text(json.dumps({'path':str(catalog_path),'sha256':catalog_sha256,'pool_sha256':pool['pool_sha256']},indent=2)+'\n')
   table=SC['table'];cx,cy,cz=table['center'];sx,sy,sz=table['size']
   bounds=[cx-sx/2,cy-sy/2,cx+sx/2,cy+sy/2]
   hard_seed=a.seed+a.episode_id
   clutter_config=clutter_config_for_episode(pool_path,a.episode_id,catalog_path=catalog_path)
   for placement_attempt in range(32):
    try:
     hard_plan=sample_hard_scene(hard_seed+placement_attempt*1000003,episode_index=a.episode_id,batch_seed=a.batch_seed,
         table_bounds_xy=bounds,tabletop_z=cz+sz/2,
         protected_regions=SC['hard']['protected_regions_xy'],light_paths=['/World/Light'],
         config=clutter_config)
     break
    except ValueError as exc:
     if 'No nonoverlapping location' not in str(exc):raise
   else:raise RuntimeError(f'ICL017 hard placement failed after 32 deterministic seeds for episode {a.episode_id}')
   hard_plan['requested_seed']=a.seed
   hard_plan['placement_attempt']=placement_attempt
   hard_plan['table']['rendered_as']='native_table_solid_color_no_cloth_usd'
   hard_plan['plan_sha256']=hashlib.sha256(json.dumps({k:v for k,v in hard_plan.items() if k!='plan_sha256'},sort_keys=True).encode()).hexdigest()
  SC['table_appearance']=hard_plan['table']
  (a.out/'hard_scene_plan.json').write_text(json.dumps(hard_plan,indent=2)+'\n')
 resolved_robot_usd=Path(common['robot']['usd_path']).resolve()
 if a.franka_usd is not None and a.franka_usd.resolve()!=resolved_robot_usd:
  raise ValueError(f'Robot USD must be the resolved shared Franka asset: {resolved_robot_usd}')
 a.franka_usd=resolved_robot_usd
 for spec in list(SC['objects'].values())+list(SC.get('reserve_objects',{}).values()):spec['usd']=str((a.config.resolve().parent/spec['usd']).resolve())
 (a.out/'scene_config_used.yml').write_text(yaml.safe_dump(SC,sort_keys=False))
 report={'task':'ICL017','robot':'dual_franka','accepted':False,'robot_task_success':False,'independent_task_success':False,'instruction':SC['task']['instruction'],'status':'preflight','action_contract':'one_held_joint_target_per_observation_v1','limitations':['Finger contact and friction retain the tong; the tong rails use passive spring hinges.' if friction_only_grasp else 'A post-contact FixedJoint retains the tong hub while the fingers actuate the two hinged rails.','The planner covers robot and table collision; held-tool and object contact are evaluated in PhysX.']}
 report['franka_config']=common_snapshot
 report['shared_resources']={'source':bundle['resources_source'],'sha256':bundle['resources_sha256'],'snapshot':'shared_resources_used.json'}
 report['table_appearance']=SC['table_appearance']
 report['active_arms']=list(active_sides)
 report['arm_selection']={'method':'nearest_base_xy_to_tool','selected':list(active_sides)} if len(active_sides)==1 else {'method':'both_arms'}
 if hard_plan:report['hard_scene']={'plan_file':'hard_scene_plan.json','selected_asset_ids':[v['asset']['id'] for v in hard_plan['distractors']],'lighting_generalization':hard_plan['lighting_generalization']}
 report['speed_profile']=a.speed_profile
 report['timing']={'render_read_wall_s':0.,'observation_storage_wall_s':0.,'video_encode_wall_s':0.,'capture_count':0}
 def save():
  report['wall_elapsed_s']=time.perf_counter()-wall_started
  (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
 from icl010_asset_paths import resolve_assets
 asset_root,a.franka_usd,missing,candidates=resolve_assets(SC,REPO,a.asset_root,a.franka_usd)
 os.environ['ROBODOJO_ASSET_ROOT']=str(asset_root.resolve())
 required=[asset_root/'Robots/franka/panda.urdf',ICL010_REFERENCE/'franka_curobo_reference.yml',REPO/'env/robot_manager/robot_config/franka.py',REPO/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit']+[Path(o['usd']) for o in list(SC['objects'].values())+list(SC.get('reserve_objects',{}).values())]
 required.extend(Path(o['usd']) for o in SC.get('distractors',[]))
 if shared_red_tongs:required.append(TASK_ASSETS/tong_asset_name)
 if SC.get('camera_stand'):required.append(Path(SC['camera_stand']['usd']))
 required.extend(Path(o['visual_usd']) for o in SC.get('receivers',{}).values() if o.get('visual_usd'))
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
 app=None;captures={};modalities=None;observation_trace=None;video_index=None;records=None;tool_trace=None;cap={'frame':0};rc=1
 try:
  from t04_launch import launch_app
  app=launch_app(REPO,a.gpu,a.out/'kit.log',a.graphics_gpu)
  import numpy as np,torch,omni.usd
  import isaaclab.sim as sim_utils
  from isaaclab.assets import Articulation
  from isaacsim.core.prims import SingleRigidPrim
  from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,PhysicsSchemaTools,Gf
  from omni.physx import get_physx_simulation_interface
  import transforms3d as t3d
  import env.global_configs as paths
  paths.ASSETS_PATH=str(asset_root)
  paths.OBJECTS_PATH=str(asset_root/'Object/RoboDojo')
  paths.ROBOTS_PATH=str(asset_root/'Robots')
  from env.robot_manager.robot_config.franka import get_robot_config
  sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT,device='cuda:0'))
  stage=omni.usd.get_context().get_stage()
  table_spawn=sim_utils.CuboidCfg
  if not a.hard and SC['table_appearance']['kind'] in ('pattern','wood'):
   from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCuboidCfg
   table_spawn=MeshCuboidCfg
  table_cfg=table_spawn(size=tuple(SC['table']['size']),collision_props=sim_utils.CollisionPropertiesCfg())
  table_cfg.func('/World/Table',table_cfg,translation=tuple(SC['table']['center']))
  from shared_runtime.official_environment import apply_table_color
  from isaacsim.core.prims import SingleXFormPrim
  if a.hard:
   report['table_visual']=apply_table_color(stage,'/World/Table',tuple(hard_plan['table']['base_color_rgb']),SingleXFormPrim('/World/Table'))
  elif a.table_style=='clean':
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
  if hard_plan and hard_plan['lighting']:
   light_prim.GetAttribute('inputs:color').Set(Gf.Vec3f(*hard_plan['lighting'][0]['color_rgb']))
   light['color_rgb']=hard_plan['lighting'][0]['color_rgb']
  report['light_stage_readback']={'intensity':float(light_prim.GetAttribute('inputs:intensity').Get()),'color_rgb':list(light_prim.GetAttribute('inputs:color').Get())}
  if not np.allclose(report['light_stage_readback']['color_rgb'],light.get('color_rgb',[1.,1.,1.]),atol=1e-5):raise RuntimeError('Dome light color readback mismatch')
  if SC.get('camera_stand'):
   from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
   report['camera_stand']=ensure_icl010_head_camera_stand(stage,common,sim_utils)
  arms={};home=ROB['rest_joints']
  robot_cfg=get_robot_config();robot_cfg.spawn.usd_path=str(a.franka_usd.resolve())
  if shared_red_tongs:
   robot_cfg.spawn.articulation_props.solver_position_iteration_count=int(SC['tool'].get('robot_solver_position_iterations',32))
   robot_cfg.spawn.articulation_props.solver_velocity_iteration_count=int(SC['tool'].get('robot_solver_velocity_iterations',8))
  if flat_tongs:
   robot_cfg.actuators['panda_hand'].effort_limit_sim=5.0
   report['finger_effort_limit_N']=5.0
  initial_joints=dict(zip(ROB['arm_joint_names'],home))
  initial_joints.update({n:GRIP_OPEN for n in ROB['finger_joint_names']})
  for side,base in ROB['arms'].items():
   initial_joints=dict(zip(ROB['arm_joint_names'],base.get('initial_joint_pos',home)))
   initial_joints.update({n:GRIP_OPEN for n in ROB['finger_joint_names']})
   arms[side]=Articulation(robot_cfg.replace(prim_path='/World/Robot_'+side,init_state=robot_cfg.init_state.replace(pos=tuple(base['base_pos']),rot=tuple(base['base_quat_wxyz']),joint_pos=initial_joints)))
  bodies={};destination={}
  for side,spec in SC['objects'].items():
   path='/World/Object_'+side
   q=t3d.quaternions.axangle2quat([0,0,1],math.radians(spec['yaw_deg']))
   spawn=sim_utils.UsdFileCfg(usd_path=spec['usd']);spawn.func(path,spawn,translation=tuple(spec['pos']),orientation=tuple(q))
   bodies[side]=SingleRigidPrim(path,name='object_'+side)
   theta=math.radians(spec['target_yaw_deg']);destination[side]={'position':spec['target_position'],'toe_direction':[math.cos(theta),math.sin(theta),0]}

  reserve_bodies={}
  for side,spec in SC.get('reserve_objects',{}).items():
   path='/World/Reserve_'+side
   q=t3d.quaternions.axangle2quat([0,0,1],math.radians(spec['yaw_deg']))
   spawn=sim_utils.UsdFileCfg(usd_path=spec['usd']);spawn.func(path,spawn,translation=tuple(spec['pos']),orientation=tuple(q))
   reserve_bodies[side]=SingleRigidPrim(path,name='reserve_'+side)
  all_bodies={**{SC['objects'][s]['name']:b for s,b in bodies.items()},**{SC['reserve_objects'][s]['name']:b for s,b in reserve_bodies.items()}}
  from icl017_scene import create_receivers,cube
  table_top=SC['table']['center'][2]+SC['table']['size'][2]/2
  if not flat_tongs:
   for side,(x,y,_) in SC['tool']['placements'].items():
    cube(stage,f'/World/TongStand_{side}',[x,y,table_top+.06],[.11,.055,.12],(.45,.45,.45))
  tool_bodies={};hub_bodies={}
  for side,base in SC['tool']['placements'].items():
   path='/World/Tongs_'+side
   tong_usd=TASK_ASSETS/tong_asset_name if shared_red_tongs else TASK_ASSETS/('spring_tongs_flat_physical.usda' if flat_tongs else 'spring_tongs.usda')
   spawn=sim_utils.UsdFileCfg(usd_path=str(tong_usd));spawn.func(path,spawn,translation=tuple(base),orientation=(1.,0.,0.,0.) if flat_tongs else tuple(t3d.euler.euler2quat(-math.pi/2,0,0)))
   if shared_red_tongs:
    masses={'Hub':float(SC['tool'].get('hub_mass_kg',.1)),'LeftRail':float(SC['tool'].get('rail_mass_kg',.05)),'RightRail':float(SC['tool'].get('rail_mass_kg',.05))}
    for part,mass in masses.items():
     prim=stage.GetPrimAtPath(path+'/'+part)
     UsdPhysics.MassAPI(prim).GetMassAttr().Set(mass)
     solver=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
     solver.CreateSolverPositionIterationCountAttr().Set(int(SC['tool'].get('tool_solver_position_iterations',32)))
     solver.CreateSolverVelocityIterationCountAttr().Set(int(SC['tool'].get('tool_solver_velocity_iterations',8)))
    report['tool_solver']={'masses_kg':masses,'position_iterations':int(SC['tool'].get('tool_solver_position_iterations',32)),
      'velocity_iterations':int(SC['tool'].get('tool_solver_velocity_iterations',8))}
    if friction_only_grasp:
     # A constant rest angle is a passive spring, not an action-driven motor.
     for hinge,sign in (('LeftRailHinge',1.),('RightRailHinge',-1.)):
      drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(path+'/'+hinge),'angular')
      drive.GetTargetPositionAttr().Set(sign*float(SC['tool'].get('hinge_open_angle_deg',23.)))
      drive.GetStiffnessAttr().Set(float(SC['tool'].get('passive_hinge_stiffness',.02)))
      drive.GetMaxForceAttr().Set(float(SC['tool'].get('hinge_open_max_force',.2)))
   if flat_tongs:
    UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path+'/LeftRail')).CreateFilteredPairsRel().AddTarget(path+'/RightRail')
    for part in ('Hub','LeftRail','RightRail'):
     PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path+'/'+part)).CreateThresholdAttr().Set(0.)
   tool_bodies[side]={part:SingleRigidPrim(path+'/'+part,name='tongs_'+side+'_'+part) for part in ('LeftRail','RightRail')}
   if flat_tongs:hub_bodies[side]=SingleRigidPrim(path+'/Hub',name='tongs_'+side+'_Hub')
  report['tool_model']={'mode':SC['tool']['mode'],'usd':str(tong_usd),'loose_tool_pickup':True,'starts_flat_on_table':flat_tongs,'rigid_attachment_after_grasp':not friction_only_grasp,'rounded_physical_grip_sleeves':grip_sleeves,'passive_hinge_drive_stiffness':float(SC['tool'].get('passive_hinge_stiffness',.02)) if friction_only_grasp else .02 if shared_red_tongs else .01 if flat_tongs else .015}
  report['tool_model']['asset_sha256']=hashlib.sha256(tong_usd.read_bytes()).hexdigest()
  create_receivers(stage,SC,sim_utils)
  if hard_plan:
   from shared_runtime.hard_scene_usd import spawn_distractor
   for i,item in enumerate(hard_plan['distractors']):
    item['prim_path']=f'/World/SharedHardDistractors/item_{i:03d}'
    spawn_distractor(stage,item)
   report['hard_scene']['distractor_count']=len(hard_plan['distractors'])
  clutter_bodies={}
  if SC.get('distractors'):
   from env.scene_manager.objects.rigid import RigidObject
   for spec in SC['distractors']:
    category=spec['category'];theta=math.radians(spec['yaw_deg'])/2
    clutter_bodies[spec['name']]=RigidObject(prim_path=f'/World/Rigid/{category}/{category}_0_0',usd_path=spec['usd'],inst_config={'visual':{'color':spec.get('visual_color_rgb')},'physics':{'type':'rigid','mass':float(spec['mass_kg']),'static_friction':.6,'dynamic_friction':.5,'restitution':.05}},env_origin=[0.,0.,0.],default_pos=(*spec['pos_xy_m'],spec['initial_z_m']),default_ori=(math.cos(theta),0.,0.,math.sin(theta)),scale=tuple(spec['scale']))
  from icl010_clutter import ClutterGuard
  clutter_guard=ClutterGuard(SC.get('distractors',[]),clutter_bodies)
  # Use the banana's 7 cm half-length as a conservative bound for both fruit bodies.
  clutter_guard.shoe_corners=np.array([[-.07,0,0],[.07,0,0],[0,-.07,0],[0,.07,0]])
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
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
  report['finger_pad_material_readback']={}
  for side in arms:
   for finger in ('panda_leftfinger','panda_rightfinger'):
    prim=stage.GetPrimAtPath(f'/World/Robot_{side}/{finger}')
    bindings=[]
    for child in Usd.PrimRange(prim):
     if child.HasAPI(UsdPhysics.CollisionAPI):
      bound,_=UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial('physics')
      bindings.append({'collision':str(child.GetPath()),'bound_material':str(bound.GetPath()) if bound else None})
    report['finger_pad_material_readback'][f'{side}_{finger}']=bindings
  report['finger_pad_body_material_readback']={}
  for side in arms:
   for finger in ('panda_leftfinger','panda_rightfinger'):
    prim=stage.GetPrimAtPath(f'/World/Robot_{side}/{finger}')
    bound,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
    report['finger_pad_body_material_readback'][f'{side}_{finger}']={
      'bound_material':str(bound.GetPath()) if bound else None,
      'applied_schemas':list(prim.GetAppliedSchemas()),
      'children':[str(x.GetPath()) for x in prim.GetChildren()]}
  print('[FINGER BODY MATERIAL] '+json.dumps(report['finger_pad_body_material_readback']),flush=True)
  print('[FINGER MATERIAL] '+json.dumps(report['finger_pad_material_readback']),flush=True)
  for side in tool_bodies:
   for rail in ('LeftRail','RightRail'):
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(f'/World/Tongs_{side}/{rail}')).CreateThresholdAttr().Set(0.)
  PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath('/World/Table')).CreateThresholdAttr().Set(0.)
  report['grasp_policy']={'method':'physical_finger_contact_and_friction_only' if friction_only_grasp else 'physical_finger_contacts_plus_post_contact_fixed_joint','artificial_attachment':not friction_only_grasp,'contact_geometry':'finger-driven red tong jaws','pad_static_friction':float(grasp_cfg.get('pad_static_friction',1.5)),'pad_dynamic_friction':float(grasp_cfg.get('pad_dynamic_friction',1.2)),'friction_combine':'max','candidate_policy':'tong_contact_with_low_lift_probe'}
  sim.reset()
  for b in list(all_bodies.values())+list(clutter_bodies.values())+[p for parts in tool_bodies.values() for p in parts.values()]+list(hub_bodies.values()):b.initialize()
  def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
  ai=[arms['left'].joint_names.index(n) for n in ROB['arm_joint_names']]
  gi=[arms['left'].joint_names.index(n) for n in ROB['finger_joint_names']]
  bi={s:ar.body_names.index(ROB['tcp_parent_link']) for s,ar in arms.items()}
  for ar in arms.values():
   ar.write_joint_state_to_sim(ar.data.default_joint_pos.clone(),torch.zeros_like(ar.data.default_joint_pos))
   ar.set_joint_position_target(ar.data.default_joint_pos.clone())
  targets={n:ar.data.default_joint_pos.clone() for n,ar in arms.items()}
  steps=0;phase='initial_settle';last_rgb=None
  # Settle the loose hinged tool before any preview or recorded RGB frame.
  warmup_steps=math.ceil(float(SC['tool'].get('unrecorded_open_settle_s',1.5))/DT)
  for _ in range(warmup_steps):
   for side,ar in arms.items():ar.set_joint_position_target(targets[side]);ar.write_data_to_sim()
   sim.step(render=False)
   for ar in arms.values():ar.update(DT)
  report['unrecorded_open_settle_s']=warmup_steps*DT
  report['robot_initial_joint_pos']={}
  for side,ar in arms.items():
   configured=np.asarray(ROB['arms'][side]['initial_joint_pos'],dtype=float)
   measured=array(ar.data.joint_pos[0,ai]).astype(float)
   error=float(np.max(np.abs(measured-configured)))
   report['robot_initial_joint_pos'][side]={'configured_rad':configured.tolist(),'measured_rad':measured.tolist(),'max_error_rad':error}
   if error>0.03:raise RuntimeError(f'{side} Franka did not settle at configured initial_joint_pos: {error:.4f} rad')
  contact_pairs_seen=set()
  finger_tong_contact_pairs=set()
  report['debug_contact_pairs_after_pickup']=[]
  def on_contact_report(contact_headers,contact_data):
   for header in contact_headers:
    first=str(PhysicsSchemaTools.intToSdfPath(header.collider0))
    second=str(PhysicsSchemaTools.intToSdfPath(header.collider1))
    pair=tuple(sorted((first,second)))
    if any('panda_'+finger+'finger' in item for item in pair for finger in ('left','right')) and any('/Tongs_' in item for item in pair):
     finger_tong_contact_pairs.add(pair)
    if pair not in contact_pairs_seen:
     contact_pairs_seen.add(pair)
     entry={'phase':phase,'colliders':list(pair)}
     report['debug_contact_pairs_after_pickup'].append(entry)
     if phase in ('light_contact_on_tongs','seat_fingers_on_tong_rails','relax_spring_tongs','tool_hold_open'):
      print('[CONTACT PAIR] '+json.dumps(entry),flush=True)
  contact_report_subscription=get_physx_simulation_interface().subscribe_contact_report_events(on_contact_report)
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
  if a.preview_only:
   for name in captures:imageio.imwrite(a.out/f'start_{name}.png',read_rgb(name))
   report['status']='preview_only';report['preview_before_motion']=True;rc=0
   save()
   return 0
  from icl010_parquet import SynchronizedParquet
  modalities=SynchronizedParquet(a.out,{n:c['resolution'] for n,c in captures.items()},
      {n:[ar.joint_names[i] for i in ai+gi] for n,ar in arms.items()},fps=RECORDING_FPS,tcp_offset_m=TCP,common=common)
  class NoTrace:
   def observation(self,*args,**kwargs):
    pass
   def control(self,*args,**kwargs):
    pass
   def close(self):
    pass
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
          report['camera_videos'][name].update(
              mount_link=wrist_cfg['mount_link'],
              hand_to_camera=camera_mounts[name][1].tolist())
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
  tool_trace=(a.out/'tool_trace.jsonl').open('w')
  def capture_observation():
   nonlocal last_rgb
   capture_started=time.perf_counter()
   sim.render();frames={name:read_rgb(name) for name in captures}
   depths={name:np.asarray(c['depth'].get_data()) for name,c in captures.items()}
   report['timing']['render_read_wall_s']+=time.perf_counter()-capture_started
   storage_started=time.perf_counter()
   observation_trace.observation(frames);robots,camera_matrices=frame_state()
   modalities.append(steps*DT,robots,depths,camera_matrices)
   tool_sample={'frame':cap['frame'],'time_s':steps*DT,'phase':phase,'arms':{}}
   for side in active_sides:
    tcp=np.asarray(robots[side]['ee_pose'][:3],float)
    hand_rot=t3d.quaternions.quat2mat(np.asarray(robots[side]['ee_pose'][3:],float))
    poses={}
    for part,body in {**tool_bodies[side],'Hub':hub_bodies[side]}.items():
     pos,quat=body.get_world_pose();poses[part]={'position_m':array(pos).tolist(),'quaternion_wxyz':array(quat).tolist()}
    tips={}
    for part in ('LeftRail','RightRail'):
     pose=poses[part];local=np.array([-0.01984 if part=='LeftRail' else 0.01984,.1709,0.])
     world=np.asarray(pose['position_m'])+t3d.quaternions.quat2mat(np.asarray(pose['quaternion_wxyz']))@local
     tips[part]=(hand_rot.T@(world-tcp)).tolist()
    tool_sample['arms'][side]={'hand_tcp_m':tcp.tolist(),'hand_quaternion_wxyz':robots[side]['ee_pose'][3:].tolist(),
      'finger_joints_m':robots[side]['fingers'].tolist(),'body_poses':poses,'tips_in_hand_m':tips,
      'tip_gap_m':float(np.linalg.norm(np.asarray(tips['LeftRail'])-np.asarray(tips['RightRail'])))}
   tool_trace.write(json.dumps(tool_sample)+'\n')
   report['timing']['observation_storage_wall_s']+=time.perf_counter()-storage_started
   encode_started=time.perf_counter()
   for name,rgb in frames.items():
    captures[name]['writer'].append_data(rgb);report['camera_videos'][name]['frames']+=1
   video_index.write(json.dumps({'frame':cap['frame'],'step':steps,'time_s':steps*DT,
       'frame_idx':cap['frame'],'timestamp':steps*DT,
       'absolute_step':int(sim.current_time_step_index),
       'recording_origin_absolute_step':recording_origin_absolute_step})+'\n')
   report['timing']['video_encode_wall_s']+=time.perf_counter()-encode_started
   report['timing']['capture_count']+=1
   cap['frame']+=1;last_rgb=frames['cam_head']
   clutter_guard.check(bodies)
  def step(intervals=1):
   nonlocal steps
   for _ in range(intervals):
    # 250 Hz / 30 FPS alternates 8- and 9-step observation intervals.
    next_frame_step=math.floor(cap['frame']/(RECORDING_FPS*DT)+.5)
    for _ in range(next_frame_step-steps):
     for side,ar in arms.items():ar.set_joint_position_target(targets[side]);ar.write_data_to_sim()
     observation_trace.control((steps+1)*DT,{side:array(t[0])[ai+gi] for side,t in targets.items()})
     sim.step(render=False)
     for ar in arms.values():ar.update(DT)
     steps+=1
     records.write(json.dumps({'step':steps,'time_s':steps*DT,'phase':phase,'arms_q':{s:array(ar.data.joint_pos[0]).tolist() for s,ar in arms.items()},'arms_target':{s:array(t[0]).tolist() for s,t in targets.items()},'objects':{s:array(b.get_world_pose()[0]).tolist() for s,b in all_bodies.items()},'clutter':{s:array(b.get_world_pose()[0]).tolist() for s,b in clutter_bodies.items()}})+'\n')
    capture_observation()
  def hold(seconds):step(math.ceil(seconds*RECORDING_FPS))
  def ee(side):
   ar=arms[side];idx=bi[side]
   pos=array(ar.data.body_link_pos_w[0,idx]);quat=array(ar.data.body_link_quat_w[0,idx])
   return pos,quat
  def set_grip(value):
   for side in active_sides:targets[side][0,gi]=value
  def desired_hand_rot(side,orientations):
   value=np.asarray(orientations[side])
   return value if value.shape==(3,3) else t3d.euler.euler2mat(math.pi,0,float(value))
  def move_dls(points,yaws,name,duration=1.5):
   nonlocal phase
   phase=name;print('[PHASE]',name,flush=True)
   starts={s:frame_state()[0][s]['ee_pose'][:3] for s in active_sides}
   count=math.ceil(duration*RECORDING_FPS)
   final_goals={}
   settle_frames=math.ceil(a.tracking_settle_seconds*RECORDING_FPS)
   stall_frames=math.ceil(a.tracking_stall_seconds*RECORDING_FPS)
   last_progress=count;best_error=float('inf');failure_reason='tracking_timeout'
   position_tolerance=.012 if name in ('descend_tongs_around_wood','place_with_spring_tongs') else .008
   for k in range(count+settle_frames):
    a0=min(1,(k+1)/count);blend=a0*a0*(3-2*a0)
    errors=[]
    for side in active_sides:
     ar=arms[side]
     goal_tcp=starts[side]*(1-blend)+np.asarray(points[side])*blend
     goal_rot=desired_hand_rot(side,yaws);goal_hand=goal_tcp-goal_rot[:,2]*TCP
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
     final_goals[side]={'tcp':np.asarray(points[side]).tolist(),
       'rotation_wxyz':t3d.quaternions.mat2quat(goal_rot).tolist()}
    step()
    # Judge convergence using the post-step measured hand pose, not the previous control tick.
    measured={};errors=[]
    for side in active_sides:
     pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
     actual_tcp=pos+rot[:,2]*TCP
     desired_rot=desired_hand_rot(side,yaws)
     _,angle=t3d.axangles.mat2axangle(desired_rot@rot.T)
     expected_tcp=starts[side]*(1-blend)+np.asarray(points[side])*blend
     err=float(np.linalg.norm(expected_tcp-actual_tcp));angle=abs(float(angle))
     errors.append((err,angle))
     measured[side]={'tcp_world_m':actual_tcp.tolist(),'goal_tcp_world_m':expected_tcp.tolist(),'position_error_m':err,'angle_error_rad':angle}
     if name=='descend_tongs_around_wood' and np.linalg.norm(actual_tcp[:2]-np.asarray(points[side])[:2])>.025:
      raise RuntimeError('Held-tool vertical descent drifted sideways')
    if k%RECORDING_FPS==0 or k==count+settle_frames-1:
     diag={'phase':phase,'elapsed_s':(k+1)/RECORDING_FPS,'tracking':measured}
     with (a.out/'tracking_progress.jsonl').open('a') as stream:stream.write(json.dumps(diag)+'\n')
     print('[TRACK] '+json.dumps(diag),flush=True)
    if k>=count:
     if all(pos<position_tolerance and angle<.06 for pos,angle in errors):break
     score=max(pos+.15*angle for pos,angle in errors)
     if score<best_error-.001:best_error=score;last_progress=k
     if k-last_progress>=stall_frames:
      failure_reason='tracking_stalled';break
   if not all(pos<position_tolerance and angle<.06 for pos,angle in errors):
    report['tracking_failure']={'phase':phase,'reason':failure_reason,'elapsed_s':(k+1)/RECORDING_FPS,'measured':measured,'position_tolerance_m':position_tolerance,'angle_tolerance_rad':.06}
    imageio.imwrite(a.out/'frames'/f'{phase}_failed.png',last_rgb)
    raise RuntimeError('Cartesian tracking failed at '+phase+' ('+failure_reason+'): '+str(errors))
   report.setdefault('moves',[]).append({'phase':phase,'goals':final_goals,'errors':errors,'elapsed_s':(k+1)/RECORDING_FPS})
   hold(.24)
  # Hold each synchronized target for one interval at the configured observation FPS.
  planner=None
  report['motion_backend']=SC['motion']['backend']
  report['planner_only_obstacles']=SC.get('planner_only_obstacles',[])
  report['object_asset_assignment']={side:spec['usd'] for side,spec in SC['objects'].items()}
  report['limitations'].append('Loose spring-joint tongs are grasped and actuated by finger contact; spring calibration and real hardware transfer remain unvalidated.')
  report['limitations'][0]='cuRobo plans self/table/clutter boxes independently per arm; joint dual-arm and carried-object mesh planning pending' if SC['motion']['backend']=='curobo' else 'DLS local IK is not a global collision planner'
  def move(points,yaws,name,duration=1.5):
   nonlocal phase
   if planner is None:return move_dls(points,yaws,name,duration)
   phase=name;print('[PHASE] '+phase+' backend=curobo',flush=True)
   move_started=time.perf_counter();start_step=steps;plan_started=time.perf_counter()
   paths=planner.plan({side:array(arms[side].data.joint_pos[0])[ai] for side in active_sides},points,yaws)
   planning_wall_s=time.perf_counter()-plan_started
   duration=minimum_duration(SC['motion'],name,duration)
   actions=synchronized_actions(paths,RECORDING_FPS,dt=DT,time_scale=float(SC['motion'].get('time_scale',4)),minimum_seconds=duration)
   for i in range(len(next(iter(actions.values())))):
    for side,values in actions.items():targets[side][0,ai]=torch.as_tensor(values[i],device=targets[side].device,dtype=targets[side].dtype)
    step()
   # Hold the planner endpoint rather than replacing its path with live differential IK.
   for k in range(math.ceil(a.tracking_settle_seconds*RECORDING_FPS)):
    measured={}
    for side in active_sides:
     pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
     actual=pos+rot[:,2]*TCP;desired=t3d.euler.euler2mat(math.pi,0,yaws[side])
     _,angle=t3d.axangles.mat2axangle(desired@rot.T)
     measured[side]={'position_error_m':float(np.linalg.norm(np.asarray(points[side])-actual)),'angle_error_rad':abs(float(angle))}
    if all(x['position_error_m']<.008 and x['angle_error_rad']<.06 for x in measured.values()):break
    if k%RECORDING_FPS==0:print('[TRACK] '+json.dumps({'phase':phase,'backend':'curobo','tracking':measured}),flush=True)
    step()
   else:
    # At a tabletop pickup the closed-loop controller can stop against the
    # physical tong before reaching the nominal TCP point. Keep this exception
    # limited to the handle-contact phase; the lift probe remains mandatory.
    if name in ('contact_tong_handles','lower_tongs_around_targets') and flat_tongs and all(
        x['position_error_m']<(.03 if name=='lower_tongs_around_targets' else .075)
        and x['angle_error_rad']<.20 for x in measured.values()):
     report['contact_region_acceptance']={'phase':name,'tracking':measured,
         'reason':'physical_tool_contact_prevents_exact_tcp_endpoint',
         'requires_subsequent_lift_probe':True}
    else:
     report['tracking_failure']={'phase':phase,'backend':'curobo','measured':measured}
     raise RuntimeError('cuRobo endpoint tracking failed: '+json.dumps(measured))
   hold(float(SC['motion'].get('post_move_hold_s',.3)))
   report.setdefault('moves',[]).append({'phase':phase,'backend':'curobo','tracking':measured,'observation_actions':len(next(iter(actions.values()))),'planning_wall_s':planning_wall_s,'wall_s':time.perf_counter()-move_started,'simulation_s':(steps-start_step)*DT,'minimum_duration_s':duration})
   save()
  def descend_vertically(points,yaws,duration=4.):
   """Plan short downward waypoints and reject any observed lateral drift."""
   nonlocal phase
   phase='descend_vertically_to_handle';print('[PHASE] '+phase,flush=True)
   starts={side:frame_state()[0][side]['ee_pose'][:3] for side in active_sides}
   max_lateral={side:0. for side in active_sides}
   final={}
   for side in active_sides:
    if np.linalg.norm(starts[side][:2]-np.asarray(points[side])[:2])>.012:
     raise RuntimeError('Vertical descent did not start over the handle')
   segments=12
   for segment in range(1,segments+1):
    fraction=segment/segments
    waypoint={side:[float(points[side][0]),float(points[side][1]),
       float(starts[side][2]*(1-fraction)+points[side][2]*fraction)] for side in active_sides}
    q_start={side:array(arms[side].data.joint_pos[0])[ai] for side in active_sides}
    q_goal={}
    for side in active_sides:
     base=ROB['arms'][side]
     goal=hand_goal_in_base(waypoint[side],yaws[side],base['base_pos'],base['base_quat_wxyz'],TCP)
     solution=planner.planners[side].solve_ik_to_joint(q_start[side].tolist(),goal,IDENTITY)
     if solution['status']=='Success':
      q_goal[side]=np.asarray(solution['joint_value'])
     else:
      # The ICL010 start pose can make cuRobo's discrete IK seed fail at a
      # nearby vertical waypoint. A small Jacobian step keeps XY locked and
      # the measured lateral-drift guard below still decides acceptance.
      ar=arms[side];pos,quat=ee(side)
      goal_rot=t3d.euler.euler2mat(math.pi,0,yaws[side]);goal_hand=np.asarray(waypoint[side])-goal_rot[:,2]*TCP
      current_rot=t3d.quaternions.quat2mat(quat)
      axis,angle=t3d.axangles.mat2axangle(goal_rot@current_rot.T)
      error=np.r_[goal_hand-pos,np.asarray(axis)*angle]
      jac=array(ar.root_physx_view.get_jacobians()[0,bi[side]-1])[:,ai]
      dq=jac.T@np.linalg.solve(jac@jac.T+.05**2*np.eye(6),error)
      bounds=array(ar.data.soft_joint_pos_limits[0])[ai]
      q_goal[side]=np.clip(q_start[side]+np.clip(dq,-.15,.15),bounds[:,0]+.001,bounds[:,1]-.001)
      report.setdefault('vertical_ik_fallbacks',[]).append({'segment':segment,'side':side,'cartesian_error_m':float(np.linalg.norm(error[:3]))})
      print('[VERTICAL IK FALLBACK] '+json.dumps(report['vertical_ik_fallbacks'][-1]),flush=True)
     joint_change=float(np.max(np.abs(q_goal[side]-q_start[side])))
     print('[VERTICAL IK] '+json.dumps({'segment':segment,'side':side,'max_joint_change_rad':joint_change}),flush=True)
     if joint_change>1.2:
      raise RuntimeError('Vertical waypoint IK changed joint branch at segment '+str(segment))
    frames=max(12,math.ceil(duration/segments*RECORDING_FPS),
       math.ceil(max(np.max(np.abs(q_goal[s]-q_start[s])) for s in active_sides)/.012))
    for k in range(frames):
     blend=(k+1)/frames
     for side in active_sides:
      values=q_start[side]*(1-blend)+q_goal[side]*blend
      targets[side][0,ai]=torch.as_tensor(values,device=targets[side].device,dtype=targets[side].dtype)
     step()
     for side in active_sides:
      point=np.asarray(points[side],float);pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
      tcp=pos+rot[:,2]*TCP
      lateral=float(np.linalg.norm(tcp[:2]-point[:2]));max_lateral[side]=max(max_lateral[side],lateral)
      final[side]={'tcp_world_m':tcp.tolist(),'goal_tcp_world_m':point.tolist(),
        'lateral_error_m':lateral,'vertical_error_m':float(abs(tcp[2]-point[2]))}
      if lateral>.025:
       report['vertical_descent']={'failed_segment':segment,'max_lateral_error_m':max_lateral,'final':final}
       save()
       raise RuntimeError('Vertical descent drifted sideways: '+json.dumps(final))
    # Resolve the next IK waypoint from a measured pose that has reached the
    # current one. A trailing position drive can otherwise make the next seed
    # appear unreachable and force a sideways Jacobian fallback.
    waypoint_error=float('inf')
    for _ in range(math.ceil(1.2*RECORDING_FPS)):
     waypoint_error=0.
     for side in active_sides:
      pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat);tcp=pos+rot[:,2]*TCP
      waypoint_error=max(waypoint_error,float(np.linalg.norm(tcp-np.asarray(waypoint[side]))))
      lateral=float(np.linalg.norm(tcp[:2]-np.asarray(points[side])[:2]))
      if lateral>.025:raise RuntimeError('Vertical waypoint settled with lateral drift: '+str(lateral))
     if waypoint_error<.003:break
     step()
    if waypoint_error>.006 and segment<segments-1:
     raise RuntimeError(f'Vertical waypoint {segment} did not settle: {waypoint_error:.4f} m')
    for side in active_sides:
     pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat);tcp=pos+rot[:,2]*TCP
     final[side]={'tcp_world_m':tcp.tolist(),'goal_tcp_world_m':np.asarray(points[side],float).tolist(),
       'lateral_error_m':float(np.linalg.norm(tcp[:2]-np.asarray(points[side])[:2])),
       'vertical_error_m':float(abs(tcp[2]-points[side][2]))}
    print('[VERTICAL WAYPOINT] '+json.dumps({'segment':segment,'of':segments,'final':final}),flush=True)
   # Let the Franka position drives finish the last downward command before
   # closing its fingers.  The previous 12-waypoint stream could leave the
   # pads 10-15 mm above the moving rail sleeves at first contact.
   hold(.5)
   for side in active_sides:
    point=np.asarray(points[side],float);pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
    tcp=pos+rot[:,2]*TCP
    lateral=float(np.linalg.norm(tcp[:2]-point[:2]));max_lateral[side]=max(max_lateral[side],lateral)
    final[side]={'tcp_world_m':tcp.tolist(),'goal_tcp_world_m':point.tolist(),
      'lateral_error_m':lateral,'vertical_error_m':float(abs(tcp[2]-point[2]))}
   if not all(v['vertical_error_m']<.012 and v['lateral_error_m']<.025 for v in final.values()):
    raise RuntimeError('Vertical descent did not reach handle contact zone: '+json.dumps(final))
   report['vertical_descent']={'max_lateral_error_m':max_lateral,'final':final,'cartesian_xy_locked':True,'segments':segments}
   print('[VERTICAL DESCENT] '+json.dumps(report['vertical_descent']),flush=True)
   save()
  def move_rotations(points,rotations,name,duration=1.5):
   """Plan full 6D hand poses for the flat-tool side approach and wrist turn."""
   nonlocal phase
   if planner is None:raise RuntimeError('Flat-tool pickup requires cuRobo full-pose planning')
   phase=name;print('[PHASE] '+phase+' backend=curobo_6d',flush=True)
   from icl010_motion import IDENTITY,synchronized_actions
   paths={}
   for side,arm_planner in planner.planners.items():
    base=ROB['arms'][side];base_rot=t3d.quaternions.quat2mat(base['base_quat_wxyz'])
    rot=np.asarray(rotations[side]);tcp=np.asarray(points[side])
    hand=tcp-rot[:,2]*TCP
    goal=np.r_[base_rot.T@(hand-np.asarray(base['base_pos'])),t3d.quaternions.mat2quat(base_rot.T@rot)].tolist()
    result=None
    for _ in range(3):
     result=arm_planner.plan_path(array(arms[side].data.joint_pos[0])[ai].tolist(),goal,IDENTITY)
     if result['status']=='Success':break
    if result['status']!='Success':raise RuntimeError('Full-pose planning failed for '+side+' at '+phase+': '+str(result.get('diagnostics')))
    paths[side]=result['position']
   actions=synchronized_actions(paths,RECORDING_FPS,dt=DT,time_scale=float(SC['motion'].get('time_scale',4)),minimum_seconds=duration)
   for i in range(len(next(iter(actions.values())))):
    for side,values in actions.items():targets[side][0,ai]=torch.as_tensor(values[i],device=targets[side].device,dtype=targets[side].dtype)
    step()
   for k in range(math.ceil(a.tracking_settle_seconds*RECORDING_FPS)):
    measured={}
    for side in active_sides:
     pos,quat=ee(side);rot=t3d.quaternions.quat2mat(quat)
     actual=pos+rot[:,2]*TCP
     _,angle=t3d.axangles.mat2axangle(np.asarray(rotations[side])@rot.T)
     measured[side]={'position_error_m':float(np.linalg.norm(np.asarray(points[side])-actual)),'angle_error_rad':abs(float(angle))}
    if all(v['position_error_m']<.008 and v['angle_error_rad']<.06 for v in measured.values()):break
    step()
   else:raise RuntimeError('Full-pose endpoint tracking failed at '+phase+': '+json.dumps(measured))
   report.setdefault('moves',[]).append({'phase':phase,'backend':'curobo_6d','tracking':measured})
   save()
  report['status']='running';save()
  recording_origin_absolute_step=int(sim.current_time_step_index)
  report['timeline_origin_sim_step']=recording_origin_absolute_step
  capture_observation();hold(1)
  if clutter_bodies:
   for _ in range(4):
    if all(np.linalg.norm(array(body.get_linear_velocity()))<.02 and np.linalg.norm(array(body.get_angular_velocity()))<.1 for body in clutter_bodies.values()):break
    hold(.5)
   else:raise RuntimeError('Clutter did not settle')
   clutter_guard.start();clutter_guard.check(bodies)
   report['clutter_settled_positions_m']={n:p.tolist() for n,p in clutter_guard.reference.items()}
   for spec in SC['distractors']:
    old=np.array([*spec['pos_xy_m'],spec['initial_z_m']]);delta=clutter_guard.reference[spec['name']]-old
    spec['planner_box']['center_m']=(np.asarray(spec['planner_box']['center_m'])+delta).tolist()
  if flat_tongs:
   settle_audit={}
   for side,parts in tool_bodies.items():
    expected=np.asarray(SC['tool']['placements'][side],float)
    for part,body in parts.items():
     pos,quat=body.get_world_pose();pos=array(pos);rot=t3d.quaternions.quat2mat(array(quat))
     yaw=math.atan2(rot[1,0],rot[0,0]);target=math.radians((20 if shared_red_tongs else 22)*(1 if part=='LeftRail' else -1))
     yaw_error=math.atan2(math.sin(yaw-target),math.cos(yaw-target))
     settle_audit[part]={'xy_drift_m':float(np.linalg.norm(pos[:2]-expected[:2])),'yaw_error_rad':float(yaw_error)}
   report['flat_tool_settle_audit']=settle_audit
   print('[FLAT TOOL SETTLE AUDIT] '+json.dumps(settle_audit),flush=True)
   if any(x['xy_drift_m']>.02 or (not shared_red_tongs and abs(x['yaw_error_rad'])>.2) for x in settle_audit.values()):
    raise RuntimeError('Articulated tongs did not settle in initial orientation')
  if SC['motion']['backend']=='curobo':
   from icl010_motion import DualFrankaPlanner,synchronized_actions,hand_goal_in_base,IDENTITY
   top=float(SC['table']['center'][2])+float(SC['table']['size'][2])/2
   planner_rob={**ROB,'arms':{side:ROB['arms'][side] for side in active_sides}}
   if len(active_sides)==1:
    planner_rob['rest_joints']=list(ROB['arms'][active_sides[0]]['initial_joint_pos'])
   report['planner_rest_joints_rad']=planner_rob['rest_joints']
   planner=DualFrankaPlanner(planner_rob,asset_root,a.out,top,table_geometry=SC['table'],planner_options=SC['motion'],physics_dt_s=DT,obstacles=SC.get('distractors',[])+SC.get('planner_only_obstacles',[]))
  for name in captures:imageio.imwrite(a.out/f'start_{name}.png',read_rgb(name))
  top=float(SC['table']['center'][2])+float(SC['table']['size'][2])/2
  # Phase 1: grasp the loose tong with the nearer Franka arm.
  grip_yaws={side:math.radians(float(SC['tool'].get('grip_yaw_deg',90.))) for side in active_sides}
  report['grip_yaw_deg']=float(SC['tool'].get('grip_yaw_deg',90.))
  tool_start={side:array((hub_bodies[side] if shared_red_tongs else parts['LeftRail']).get_world_pose()[0]) for side,parts in tool_bodies.items()}
  report['tool_settled']={side:{part:{'position_m':array(body.get_world_pose()[0]).tolist(),'quaternion_wxyz':array(body.get_world_pose()[1]).tolist()} for part,body in parts.items()} for side,parts in tool_bodies.items()}
  print('[TOOL SETTLED] '+json.dumps(report['tool_settled']),flush=True)
  hold(.5)
  pickup_x_bias=SC['tool'].get('pickup_x_bias_m',{}) if flat_tongs else {}
  pickup_y_offset=float(SC['tool'].get('pickup_y_offset_m',.035)) if flat_tongs else 0.
  pickup_tcp_above_table=float(SC['tool'].get('pickup_tcp_above_table_m',.012))
  if friction_only_grasp:
   # The passive hinges change the rail angles while the loose tool settles.
   # Target the measured physical sleeve centers, not the nominal hub pose.
   tool_grip={};report['measured_sleeve_grasp']={}
   for side,parts in tool_bodies.items():
    sleeves=[]
    for part,local_x in (('LeftRail',-.013),('RightRail',.013)):
     bp,bq=parts[part].get_world_pose()
     sleeves.append(array(bp)+t3d.quaternions.quat2mat(array(bq))@np.array([local_x,pickup_y_offset,0.]))
    mid=np.mean(sleeves,axis=0);span=sleeves[1]-sleeves[0]
    yaw_correction=math.atan2(float(span[1]),float(span[0]))
    grip_yaws[side]+=yaw_correction
    tool_grip[side]=[float(mid[0])+float(pickup_x_bias.get(side,0.)),float(mid[1]),top+pickup_tcp_above_table]
    report['measured_sleeve_grasp'][side]={'sleeves_world_m':[v.tolist() for v in sleeves],
      'target_tcp_world_m':tool_grip[side],'grip_yaw_deg':math.degrees(grip_yaws[side])}
   print('[MEASURED SLEEVE GRASP] '+json.dumps(report['measured_sleeve_grasp']),flush=True)
  else:
   tool_grip={side:[float(p[0])+float(pickup_x_bias.get(side,0.)),float(p[1])+pickup_y_offset,top+(pickup_tcp_above_table if shared_red_tongs else .04 if flat_tongs else .198)] for side,p in tool_start.items()}
  report['pickup_tcp_above_table_m']=pickup_tcp_above_table
  if flat_tongs:report['flat_pickup_x_bias_m']=pickup_x_bias
  set_grip(GRIP_OPEN)
  if flat_tongs:
   move({s:[v[0],v[1],top+.30] for s,v in tool_grip.items()},grip_yaws,'approach_flat_tongs_from_above',2)
   descend_vertically(tool_grip,grip_yaws)
  else:
   move({s:[v[0],v[1],top+.40] for s,v in tool_grip.items()},grip_yaws,'approach_loose_tongs',2)
   move(tool_grip,grip_yaws,'contact_tong_handles',2)
  phase='light_contact_on_tongs'
  if friction_only_grasp:
   contact_effort=float(SC['tool'].get('friction_contact_finger_effort_N',25.))
   for side in active_sides:arms[side].write_joint_effort_limit_to_sim(contact_effort,joint_ids=gi)
   report['friction_contact_finger_effort_N']=contact_effort
  first_contact=None
  for commanded in np.arange(.039,.005,-.001):
   set_grip(float(commanded));hold(.10)
   measured=array(arms[active_sides[0]].data.joint_pos[0])[gi]
   deflection=measured-commanded
   if np.max(deflection)>.003 and np.min(deflection)<.0005 and (not friction_only_grasp or commanded<.014):
    raise RuntimeError('One-sided tong contact during pickup: '+json.dumps({'commanded_m':float(commanded),'deflection_m':deflection.tolist()}))
   if np.min(deflection)>.0005 and np.max(deflection)/np.min(deflection)<3.:
    first_contact={'time_s':steps*DT,'commanded_finger_joint_m':float(commanded),'measured_finger_joint_m':measured.tolist(),'deflection_m':deflection.tolist(),'both_fingers_deflected':True}
    break
  report['first_finger_contact']=first_contact
  report['tool_at_first_contact_pose']={side:{part:array(body.get_world_pose()[0]).tolist() for part,body in parts.items()} for side,parts in tool_bodies.items()}
  report['finger_tong_contact_pairs_at_attachment']=[list(pair) for pair in sorted(finger_tong_contact_pairs)]
  if first_contact is None:raise RuntimeError('No two-finger contact detected on tongs')
  if flat_tongs:
   report['two_finger_handle_alignment']={}
   for side,parts in tool_bodies.items():
    ar=arms[side];hp,hq=ee(side);rot=t3d.quaternions.quat2mat(hq)
    axis=rot[:,1]
    handle_points=[]
    for part,body in parts.items():
     bp,bq=body.get_world_pose()
     local_x=(-.013 if part=='LeftRail' else .013) if friction_only_grasp else 0.
     handle_points.append(array(bp)+t3d.quaternions.quat2mat(array(bq))@np.array([local_x,pickup_y_offset,0.]))
    center=np.mean(handle_points,axis=0)
    fingers={name:array(ar.data.body_link_pos_w[0,ar.body_names.index(name)]) for name in ('panda_leftfinger','panda_rightfinger')}
    signed={name:float(np.dot(pos-center,axis)) for name,pos in fingers.items()}
    mid=np.mean(list(fingers.values()),axis=0)
    mid_xy_error=float(np.linalg.norm(mid[:2]-center[:2]))
    passed=signed['panda_leftfinger']*signed['panda_rightfinger']<0 and mid_xy_error<(.012 if friction_only_grasp else .04)
    measured_finger_q=array(ar.data.joint_pos[0])[gi]
    report['two_finger_handle_alignment'][side]={'signed_finger_positions_m':signed,'finger_mid_to_handle_xy_m':mid_xy_error,'measured_finger_joint_m':measured_finger_q.tolist(),'contact_deflection_m':(measured_finger_q-first_contact['commanded_finger_joint_m']).tolist(),'passed':bool(passed)}
    if not passed:raise RuntimeError('Two fingers did not straddle the central tong handle: '+json.dumps(report['two_finger_handle_alignment'][side]))
   print('[HANDLE STRADDLE] '+json.dumps(report['two_finger_handle_alignment']),flush=True)
  if not friction_only_grasp:
   # Retain the previous assisted variant for reproducibility.
   for side,parts in tool_bodies.items():
    hp,hq=ee(side);tp,tq=(hub_bodies[side] if flat_tongs else parts['LeftRail']).get_world_pose()
    hand_rot=t3d.quaternions.quat2mat(hq);tool_rot=t3d.quaternions.quat2mat(array(tq))
    local=hand_rot.T@(array(tp)-hp);relative=t3d.quaternions.mat2quat(hand_rot.T@tool_rot)
    joint=UsdPhysics.FixedJoint.Define(stage,f'/World/ToolHold_{side}')
    joint.CreateBody0Rel().SetTargets([f'/World/Robot_{side}/panda_hand'])
    joint.CreateBody1Rel().SetTargets([f'/World/Tongs_{side}/'+('Hub' if flat_tongs else 'LeftRail')])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in local]))
    joint.CreateLocalRot0Attr(Gf.Quatf(float(relative[0]),Gf.Vec3f(*[float(v) for v in relative[1:]])))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0));joint.CreateLocalRot1Attr(Gf.Quatf(1))
  else:
   if any(stage.GetPrimAtPath(f'/World/ToolHold_{side}').IsValid() for side in active_sides):
    raise RuntimeError('Friction-only run unexpectedly contains a ToolHold joint')
  report['grasp_assist']='none_friction_contact_only' if friction_only_grasp else 'physics_fixed_joint_created_after_finger_contact'
  if shared_red_tongs:
   for side in active_sides:
    for hinge in ('LeftRailHinge','RightRailHinge'):
     drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular')
     if not friction_only_grasp:drive.GetTargetPositionAttr().Set(0.)
     drive.GetDampingAttr().Set(float(SC['tool'].get('hinge_damping_after_grasp',.01)))
   report['spring_policy']='constant_open_rest_angle_finger_driven_close' if friction_only_grasp else 'both_finger_contact_before_close_then_finger_synchronized_opening'
  hold(.3)
  if flat_tongs:
   post_attachment_effort=float(SC['tool'].get('post_attachment_finger_effort_N',100.))
   for side in active_sides:arms[side].write_joint_effort_limit_to_sim(post_attachment_effort,joint_ids=gi)
   report['finger_effort_after_attachment_N']=post_attachment_effort
  phase='seat_fingers_on_tong_rails';set_grip(float(SC['tool'].get('seat_finger_joint_m',.006)));hold(.8)
  report['tool_pre_lift_pose']={side:{part:array(body.get_world_pose()[0]).tolist() for part,body in parts.items()} for side,parts in tool_bodies.items()}
  report['finger_pre_lift_joint_m']={side:array(arms[side].data.joint_pos[0])[gi].tolist() for side in active_sides}
  print('[TOOL PRE LIFT] '+json.dumps({'tool':report['tool_pre_lift_pose'],'finger_joint':report['finger_pre_lift_joint_m']}),flush=True)

  if flat_tongs:
   lift_clearance=.17 if friction_only_grasp and float(SC['tool'].get('post_lift_roll_deg',0.)) else .09
   move({s:[v[0],v[1],v[2]+lift_clearance] for s,v in tool_grip.items()},grip_yaws,'lift_flat_tongs',2)
  else:
   move({s:[v[0],v[1],v[2]+.09] for s,v in tool_grip.items()},grip_yaws,'lift_loose_tongs',2)
  phase='tool_hold_after_lift';hold(.6)
  report['tool_pickup_probe']={side:{part:float(array(body.get_world_pose()[0])[2]-tool_start[side][2]) for part,body in parts.items()} for side,parts in tool_bodies.items()}
  if not all(min(x.values())>.055 for x in report['tool_pickup_probe'].values()):raise RuntimeError('Loose tong pickup failed physical lift probe')
  report['pickup_joint2_lower_limit_margin_rad']={side:float(array(arms[side].data.joint_pos[0])[ai[1]]-array(arms[side].data.soft_joint_pos_limits[0])[ai[1],0]) for side in active_sides}
  if not all(margin>.05 for margin in report['pickup_joint2_lower_limit_margin_rad'].values()):
   raise RuntimeError('Pickup leaves Franka joint2 too close to its lower limit: '+json.dumps(report['pickup_joint2_lower_limit_margin_rad']))
  print('[TOOL PICKUP] '+json.dumps(report['tool_pickup_probe']),flush=True)
  if friction_only_grasp and float(SC['tool'].get('post_lift_roll_deg',0.)):
   total_roll=float(SC['tool']['post_lift_roll_deg'])
   roll_steps=round(abs(total_roll)/30.)
   for roll_step in range(roll_steps):
    fraction=total_roll/roll_steps
    roll_points={};roll_rotations={}
    for side in active_sides:
     hp,hq=ee(side);old_rot=t3d.quaternions.quat2mat(hq)
     roll_points[side]=(hp+old_rot[:,2]*TCP).tolist()
     roll_rotations[side]=old_rot@t3d.euler.euler2mat(0.,math.radians(fraction),0.)
    move_rotations(roll_points,roll_rotations,'roll_held_tongs_'+str(roll_step+1),1.2)
    report.setdefault('tool_post_roll_probe',[]).append({side:{part:float(array(body.get_world_pose()[0])[2]-tool_start[side][2]) for part,body in parts.items()} for side,parts in tool_bodies.items()})
    print('[TOOL ROLL PROBE] '+json.dumps(report['tool_post_roll_probe'][-1]),flush=True)
    if not all(min(x.values())>.05 for x in report['tool_post_roll_probe'][-1].values()):
     raise RuntimeError('Tong slipped during post-lift wrist roll')
  def tong_tips(side):
   result=[]
   for part,body in tool_bodies[side].items():
    bp,bq=body.get_world_pose();result.append(array(bp)+t3d.quaternions.quat2mat(array(bq))@np.array([-0.01984 if part=='LeftRail' else 0.01984,.1709,0.]) if shared_red_tongs else np.array([0.,.35,0.]))
   return np.asarray(result)
  report['tip_gap_held_closed_m']={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
  report['finger_joint_held_closed_m']={side:array(arms[side].data.joint_pos[0])[gi].tolist() for side in active_sides}
  closed_gap_limit=.065 if grip_sleeves else .06
  report['closed_gap_limit_m']=closed_gap_limit
  if flat_tongs and not all(gap<closed_gap_limit for gap in report['tip_gap_held_closed_m'].values()):
   raise RuntimeError('Held tong jaws did not close enough before release: '+json.dumps(report['tip_gap_held_closed_m']))
  if flat_tongs:
   for side in active_sides:
    for hinge in (('LeftRailHinge','RightRailHinge') if shared_red_tongs else ('LeftElasticHinge','RightElasticHinge')):
     drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular')
     drive.GetStiffnessAttr().Set(float(SC['tool'].get('passive_hinge_stiffness',.02)) if friction_only_grasp else .02 if shared_red_tongs else .01)
     drive.GetMaxForceAttr().Set(float(SC['tool'].get('hinge_open_max_force',.05)) if shared_red_tongs else .5)
   report['passive_spring_enabled_after_pickup']=True
  operation_finger_joint=float(SC['tool'].get('operation_finger_joint_m',.036))
  required_tip_gap=float(SC['tool'].get('min_open_tip_gap_m',.14))
  maximum_tip_gap=float(SC['tool'].get('max_open_tip_gap_m',.17))
  if not 0.<operation_finger_joint<=GRIP_OPEN:raise ValueError('Invalid tong operation finger opening')
  open_angle=float(SC['tool'].get('hinge_open_angle_deg',20.))
  ramp_frames=math.ceil(float(SC['tool'].get('hinge_open_ramp_s',1.2))*RECORDING_FPS)
  target_tip_gap=float(SC['tool'].get('hinge_target_tip_gap_m',.168))
  finger_lead_fraction=float(SC['tool'].get('opening_finger_lead_fraction',.08))
  if not (0.<target_tip_gap<=maximum_tip_gap and 0.<=finger_lead_fraction<=(.5 if friction_only_grasp else .2)):
   raise ValueError('Invalid tong opening feedback parameters')
  def open_tongs_with_gap_feedback():
   """Let the spring open the rails while the fingers follow measured jaw motion."""
   start_finger={side:float(np.mean(array(arms[side].data.joint_pos[0])[gi])) for side in active_sides}
   start_commanded_finger={side:float(np.mean(array(targets[side][0,gi]))) for side in active_sides}
   opening_base=(start_finger if phase=='open_spring_tongs' else start_commanded_finger) if friction_only_grasp else start_finger
   start_gap={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
   friction_speed=float(SC['tool'].get('friction_open_speed_m_s',.004))
   if friction_only_grasp and friction_speed<=0.:raise ValueError('friction_open_speed_m_s must be positive')
   max_frames=(math.ceil(max(operation_finger_joint-v for v in opening_base.values())/friction_speed*RECORDING_FPS)+45
      if friction_only_grasp else ramp_frames+math.ceil(1.5*RECORDING_FPS))
   initial_hub_in_hand={}
   if friction_only_grasp:
    for side in active_sides:
     hp,hq=ee(side);hub_pos=hub_bodies[side].get_world_pose()[0]
     initial_hub_in_hand[side]=t3d.quaternions.quat2mat(hq).T@(array(hub_pos)-hp)
   for frame in range(1,max_frames+1):
    u=min(1.,frame/ramp_frames);smooth=u*u*(3.-2.*u)
    for side in active_sides:
     measured_gap=float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1]))
     gap_fraction=min(1.,max(0.,(measured_gap-start_gap[side])/max(.001,target_tip_gap-start_gap[side])))
     finger_fraction=min(smooth,gap_fraction+finger_lead_fraction)
     if friction_only_grasp:
      speed_fraction=frame*friction_speed/RECORDING_FPS/max(.001,operation_finger_joint-opening_base[side])
      finger_fraction=min(finger_fraction,speed_fraction)
     finger_target=opening_base[side]+(operation_finger_joint-opening_base[side])*finger_fraction
     targets[side][0,gi]=finger_target
     if not friction_only_grasp:
      for hinge,sign in (('LeftRailHinge',1.),('RightRailHinge',-1.)):
       UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular').GetTargetPositionAttr().Set(sign*open_angle*smooth)
    step()
    if friction_only_grasp:
     for side in active_sides:
      hp,hq=ee(side);hub_pos=hub_bodies[side].get_world_pose()[0]
      hub_in_hand=t3d.quaternions.quat2mat(hq).T@(array(hub_pos)-hp)
      slip=float(np.linalg.norm(hub_in_hand-initial_hub_in_hand[side]))
      report.setdefault('friction_open_trace',[]).append({'phase':phase,'frame':frame,'side':side,
       'target_finger_joint_m':array(targets[side][0,gi]).tolist(),
       'measured_finger_joint_m':array(arms[side].data.joint_pos[0])[gi].tolist(),
       'tip_gap_m':float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])),
       'hub_in_hand_m':hub_in_hand.tolist(),'relative_hub_displacement_m':slip})
      if slip>.018:
       report['friction_grasp_slip_m']={'phase':phase,'frame':frame,'side':side,'relative_hub_displacement_m':slip}
       raise RuntimeError('Tong slipped out of friction grasp while opening: '+json.dumps(report['friction_grasp_slip_m']))
    if frame>=ramp_frames and all(
      float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1]))>=target_tip_gap-.003 and
      float(np.mean(array(arms[side].data.joint_pos[0])[gi]))>=operation_finger_joint-.001
      for side in active_sides):break
   final_gap={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
   final_finger={side:float(np.mean(array(arms[side].data.joint_pos[0])[gi])) for side in active_sides}
   audit={'elapsed_s':frame/RECORDING_FPS,'start_gap_m':start_gap,'final_gap_m':final_gap,
     'start_finger_joint_m':start_finger,'start_commanded_finger_joint_m':start_commanded_finger,'final_finger_joint_m':final_finger,
     'target_gap_m':target_tip_gap,'finger_lead_fraction':finger_lead_fraction}
   report.setdefault('opening_feedback_audits',[]).append({'phase':phase,**audit})
   if not all(final_gap[side]>=target_tip_gap-.003 and final_finger[side]>=operation_finger_joint-.001 for side in active_sides):
    raise RuntimeError('Tong and gripper did not finish opening together: '+json.dumps(audit))
   for side in active_sides:
    targets[side][0,gi]=operation_finger_joint
    if not friction_only_grasp:
     for hinge,sign in (('LeftRailHinge',1.),('RightRailHinge',-1.)):
      UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular').GetTargetPositionAttr().Set(sign*open_angle)
   return audit
  if flat_tongs:
   release_effort=float(SC['tool'].get('release_finger_effort_N',10.))
   for side in active_sides:arms[side].write_joint_effort_limit_to_sim(release_effort,joint_ids=gi)
   report['release_finger_effort_N']=release_effort
  phase='relax_spring_tongs'
  if shared_red_tongs:
   open_tongs_with_gap_feedback()
   report['hinge_open_ramp_s']=ramp_frames/RECORDING_FPS
   report['finger_open_follows_measured_tong_gap']=True
  else:set_grip(operation_finger_joint)
  report['open_tip_gap_progress_m']=[]
  for _ in range(6):
   hold(.5)
   gaps={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
   report['open_tip_gap_progress_m'].append(gaps)
   print('[OPEN GAP PROGRESS] '+json.dumps(gaps),flush=True)
   if all(gap-(.011 if shared_red_tongs else .021)>=required_tip_gap for gap in gaps.values()):break
  if shared_red_tongs:phase='tool_hold_open';hold(.6)
  report['finger_tong_contact_pairs_after_open']=[list(pair) for pair in sorted(finger_tong_contact_pairs)]
  report['tool_post_relax_probe']={side:{part:float(array(body.get_world_pose()[0])[2]-tool_start[side][2]) for part,body in parts.items()} for side,parts in tool_bodies.items()}
  if not all(min(x.values())>.05 for x in report['tool_post_relax_probe'].values()):raise RuntimeError('Tong slipped when relaxing grip for wider jaw opening')
  print('[TOOL RELAXED] '+json.dumps(report['tool_post_relax_probe']),flush=True)
  # Phase 2: position the held jaws around the target while keeping handle contact.
  initial={side:array(body.get_world_pose()[0]) for side,body in bodies.items()}
  report['tip_gap_after_handle_relax_m']={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
  report['finger_joint_after_open_m']={side:array(arms[side].data.joint_pos[0])[gi].tolist() for side in active_sides}
  report['finger_joint_open_target_m']=operation_finger_joint
  report['free_air_jaw_opening_m']={side:report['tip_gap_after_handle_relax_m'][side]-report['tip_gap_held_closed_m'][side] for side in active_sides}
  report['required_open_tip_gap_m']=required_tip_gap
  report['clear_jaw_aperture_m']={side:max(0.,gap-(.011 if shared_red_tongs else .021)) for side,gap in report['tip_gap_after_handle_relax_m'].items()}
  print('[FREE AIR JAW ACTUATION] '+json.dumps(report['free_air_jaw_opening_m']),flush=True)
  if flat_tongs and not all(delta>.015 for delta in report['free_air_jaw_opening_m'].values()):
   raise RuntimeError('Finger opening did not physically open the held tong jaws')
  if flat_tongs and not all(gap>=required_tip_gap for gap in report['clear_jaw_aperture_m'].values()):
   raise RuntimeError('Clear jaw aperture below required minimum: '+json.dumps(report['clear_jaw_aperture_m']))
  if flat_tongs and not all(gap<=maximum_tip_gap for gap in report['tip_gap_after_handle_relax_m'].values()):
   raise RuntimeError('Held tong opening exceeded stable range: '+json.dumps(report['tip_gap_after_handle_relax_m']))
  if a.stop_after_tool_open:raise ToolDiagnosticComplete()
  held_rotations={side:t3d.quaternions.quat2mat(ee(side)[1]) for side in active_sides}
  report['held_orientation_wxyz']={side:t3d.quaternions.mat2quat(rot).tolist() for side,rot in held_rotations.items()}
  tool_grasp={};report['pre_grasp_alignment']={}
  for side,p in initial.items():
   hp,hq=ee(side);hand_tcp=hp+t3d.quaternions.quat2mat(hq)[:,2]*TCP
   tips=tong_tips(side);mid=tips.mean(axis=0)
   goal=hand_tcp+(p-mid)
   goal[2]+=(-.013 if shared_red_tongs else .012)
   tool_grasp[side]=goal.tolist()
   report['pre_grasp_alignment'][side]={'tip_mid_m':mid.tolist(),'object_m':p.tolist(),'tip_gap_m':float(np.linalg.norm(tips[0]-tips[1])),'tcp_goal_m':goal.tolist()}
  print('[TIP ALIGNMENT] '+json.dumps(report['pre_grasp_alignment']),flush=True)
  current_tcp={}
  for side in active_sides:
   hp,hq=ee(side)
   current_tcp[side]=hp+t3d.quaternions.quat2mat(hq)[:,2]*TCP
  move_dls({s:[p[0],p[1],top+.22] for s,p in current_tcp.items()},held_rotations,'raise_wide_tongs_clear_table',4)
  move_dls({s:[v[0],v[1],top+.22] for s,v in tool_grasp.items()},held_rotations,'carry_tongs_to_targets',4)
  report['live_tip_alignment_before_descent']={}
  for side in active_sides:
   hp,hq=ee(side);rot=t3d.quaternions.quat2mat(hq);tcp=hp+rot[:,2]*TCP
   tip_mid=tong_tips(side).mean(axis=0);object_pos=array(bodies[side].get_world_pose()[0])
   desired_tip_mid=object_pos+np.array([0.,0.,-.013])
   corrected_goal=tcp+desired_tip_mid-tip_mid
   report['live_tip_alignment_before_descent'][side]={'tip_mid_m':tip_mid.tolist(),
      'desired_tip_mid_m':desired_tip_mid.tolist(),'corrected_tcp_goal_m':corrected_goal.tolist(),
      'correction_m':float(np.linalg.norm(corrected_goal-np.asarray(tool_grasp[side])))}
   if report['live_tip_alignment_before_descent'][side]['correction_m']>.06:
    raise RuntimeError('Held tongs drifted too far before wood-block descent')
   tool_grasp[side]=corrected_goal.tolist()
  move_dls(tool_grasp,held_rotations,'descend_tongs_around_wood',4)
  report['live_tip_alignment_before_squeeze']={}
  for side in active_sides:
   tip_mid=tong_tips(side).mean(axis=0);object_pos=array(bodies[side].get_world_pose()[0])
   desired_tip_mid=object_pos+np.array([0.,0.,-.013])
   error=float(np.linalg.norm(tip_mid-desired_tip_mid))
   report['live_tip_alignment_before_squeeze'][side]={'tip_mid_m':tip_mid.tolist(),
      'desired_tip_mid_m':desired_tip_mid.tolist(),'error_m':error}
   if error>.035:raise RuntimeError('Tong tips not aligned with wood block before squeeze')
  phase='squeeze_spring_tongs';set_grip(0.)
  if flat_tongs:
   object_effort=float(SC['tool'].get('object_squeeze_finger_effort_N',60.))
   for side in active_sides:arms[side].write_joint_effort_limit_to_sim(object_effort,joint_ids=gi)
   report['object_squeeze_finger_effort_N']=object_effort
  report['jaw_actuation']='finger_contact_against_two_rails_with_passive_opening_spring'
  gap_before={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
  report['tip_gap_immediately_before_squeeze_m']=gap_before
  if shared_red_tongs and not friction_only_grasp:
   # The open-angle motor must release as the Franka fingers close.  Holding
   # it at the open target makes the spring oppose the gripper indefinitely.
   close_stiffness=float(SC['tool'].get('hinge_close_stiffness',.1))
   close_max_force=float(SC['tool'].get('hinge_close_max_force',1.0))
   for side in active_sides:
    for hinge in ('LeftRailHinge','RightRailHinge'):
     drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular')
     drive.GetStiffnessAttr().Set(close_stiffness)
     drive.GetMaxForceAttr().Set(close_max_force)
   report['hinge_close_drive']={'stiffness':close_stiffness,'max_force':close_max_force}
   close_frames=math.ceil(float(SC['tool'].get('hinge_close_ramp_s',.4))*RECORDING_FPS)
   for frame in range(1,close_frames+1):
    angle=open_angle*(1.-frame/close_frames)
    for side in active_sides:
     for hinge,sign in (('LeftRailHinge',1.),('RightRailHinge',-1.)):
      UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular').GetTargetPositionAttr().Set(sign*angle)
    step()
   report['hinge_close_ramp_s']=close_frames/RECORDING_FPS
   hold(.6)
  else:
   hold(1)
  report['closed_tip_alignment']={side:{'tip_mid_m':tong_tips(side).mean(axis=0).tolist(),'object_m':array(bodies[side].get_world_pose()[0]).tolist(),'tip_gap_m':float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1]))} for side in bodies}
  report['jaw_gap_change_m']={side:gap_before[side]-report['closed_tip_alignment'][side]['tip_gap_m'] for side in active_sides}
  report['finger_joint_at_object_squeeze_m']={side:array(arms[side].data.joint_pos[0])[gi].tolist() for side in active_sides}
  if not all(change>-.015 for change in report['jaw_gap_change_m'].values()):
   raise RuntimeError('Object spread tong jaws beyond controlled contact: '+json.dumps(report['jaw_gap_change_m']))
  print('[CLOSED TIPS] '+json.dumps(report['closed_tip_alignment']),flush=True)
  move_dls({s:[v[0],v[1],v[2]+.08] for s,v in tool_grasp.items()},held_rotations,'lift_objects_with_tongs',2)
  hold(.4)
  report['object_probe']={side:float(array(body.get_world_pose()[0])[2]-initial[side][2]) for side,body in bodies.items()}
  if not all(x>.04 for x in report['object_probe'].values()):raise RuntimeError('Object did not rise with held spring tongs')
  print('[OBJECT PROBE] '+json.dumps(report['object_probe']),flush=True)
  # Carry by the measured tool-object offset, then relax the hand to let the spring open.
  goal_positions={side:np.asarray(SC['objects'][side]['target_position']) for side in bodies}
  release_bias=np.asarray(SC['tool'].get('placement_release_bias_m',[0.,0.,0.]),dtype=float)
  if release_bias.shape!=(3,):raise ValueError('placement_release_bias_m must be a 3D offset')
  report['placement_release_bias_m']=release_bias.tolist()
  hand_goals={}
  for side,body in bodies.items():
   obj=array(body.get_world_pose()[0]);hp,hq=ee(side)
   rot=t3d.quaternions.quat2mat(hq);tcp=hp+rot[:,2]*TCP
   hand_goals[side]=(tcp+goal_positions[side]-obj+release_bias).tolist()
  move_dls({s:[v[0],v[1],top+.32] for s,v in hand_goals.items()},held_rotations,'carry_with_spring_tongs',2)
  move_dls({s:[v[0],v[1],v[2]+.015] for s,v in hand_goals.items()},held_rotations,'place_with_spring_tongs',2)
  phase='open_spring_tongs'
  operation_finger_joint=float(SC['tool'].get('release_operation_finger_joint_m',operation_finger_joint))
  report['release_operation_finger_joint_m']=operation_finger_joint
  if shared_red_tongs:
   for side in active_sides:
    for hinge in ('LeftRailHinge','RightRailHinge'):
     drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Tongs_{side}/{hinge}'),'angular')
     drive.GetStiffnessAttr().Set(float(SC['tool'].get('passive_hinge_stiffness',.02)) if friction_only_grasp else .02)
     drive.GetMaxForceAttr().Set(float(SC['tool'].get('hinge_open_max_force',.05)))
   open_tongs_with_gap_feedback()
   report['release_finger_follows_measured_tong_gap']=True
   hold(.65)
   phase='secure_empty_tongs'
   set_grip(float(SC['tool'].get('post_release_finger_joint_m',.018)))
   hold(.8)
   report['post_release_tip_gap_m']={side:float(np.linalg.norm(tong_tips(side)[0]-tong_tips(side)[1])) for side in active_sides}
   report['post_release_finger_joint_m']={side:array(arms[side].data.joint_pos[0])[gi].tolist() for side in active_sides}
   if not all(gap-.011>.037 for gap in report['post_release_tip_gap_m'].values()):
    raise RuntimeError('Regripping empty tongs closed too far around the released wood block')
  else:
   set_grip(operation_finger_joint)
   hold(1)
  move_dls({s:[v[0],v[1],top+.22] for s,v in hand_goals.items()},held_rotations,'retreat_with_tongs',2)
  destination={side:{'position':spec['target_position']} for side,spec in SC['objects'].items()}
  all_targets={SC['objects'][side]['name']:destination[side] for side in bodies}
  bodies=all_bodies
  destination=all_targets
  bodies=all_bodies
  phase='final_settle';hold(1)
  from icl017_spec import evaluate
  actual={}
  for side,b in bodies.items():
   pos,quat=b.get_world_pose();rot=t3d.quaternions.quat2mat(array(quat))
   actual[side]={'position':array(pos).tolist(),'toe_direction':rot[:,0].tolist(),'up_direction':rot[:,2].tolist()}
  speeds={side:float(np.linalg.norm(array(body.get_linear_velocity()))) for side,body in bodies.items()}
  report['final_linear_speed_m_s']=speeds
  evaluation=evaluate(actual,destination,position_tolerance=SC['task']['position_tolerance_m'],angle_tolerance_deg=SC['task']['toe_tolerance_deg'],receivers=SC['receivers'])
  evaluation['static_success']=all(speed<.02 for speed in speeds.values())
  evaluation['clutter_success']=clutter_guard.report['passed']
  evaluation['success']=evaluation['success'] and evaluation['static_success'] and evaluation['clutter_success']
  report.update(evaluation=evaluation,robot_task_success=evaluation['success'],independent_task_success=evaluation['success'],status='completed')
  imageio.imwrite(a.out/'final.png',last_rgb)
  rc=0 if evaluation['success'] else 2
 except ToolDiagnosticComplete:
  report.update(status='tool_diagnostic_complete',tool_diagnostic_passed=True);rc=0
 except Exception as exc:
  report.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());traceback.print_exc();rc=1
 finally:
  for c in captures.values():
   try:c['writer'].close()
   except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
  if records:records.close()
  if tool_trace:tool_trace.close()
  if tool_trace and shared_red_tongs:
   try:
    from collections import defaultdict
    from analyze_shared_red_tong_stability import static_metrics,moving_metrics
    grouped=defaultdict(list);all_tool_rows=[]
    for line in (a.out/'tool_trace.jsonl').open():
     row=json.loads(line);grouped[row['phase']].append(row);all_tool_rows.append(row)
    static_phases=('tool_hold_after_lift','tool_hold_open','secure_empty_tongs')
    moving_phases=('raise_wide_tongs_clear_table','carry_tongs_to_targets','lift_objects_with_tongs','carry_with_spring_tongs','retreat_with_tongs')
    static={phase:static_metrics(grouped[phase]) for phase in static_phases if grouped[phase]}
    moving={phase:moving_metrics(grouped[phase]) for phase in moving_phases if grouped[phase]}
    static_passed=all(phase in static and static[phase]['max_tip_rms_m']<.001 for phase in static_phases)
    moving_passed=all(v.get('max_high_frequency_p95_m',0.)<.003 for v in moving.values())
    report['tool_stability']={'static':static,'moving':moving,'static_limit_rms_m':.001,'moving_limit_p95_m':.003,
      'passed':bool(static_passed and moving_passed)}
    (a.out/'tool_stability.json').write_text(json.dumps(report['tool_stability'],indent=2)+'\n')
    if rc==0 and not a.stop_after_tool_open and not report['tool_stability']['passed']:rc=2
    side=active_sides[0]
    before=[row for phase_name in ('initial_settle','approach_flat_tongs_from_above','descend_vertically_to_handle') for row in grouped[phase_name]]
    opening=grouped['relax_spring_tongs']
    def gap(row):return float(row['arms'][side]['tip_gap_m'])
    def finger(row):return float(np.mean(row['arms'][side]['finger_joints_m']))
    first_gap=gap(all_tool_rows[0]);precontact_min=min(map(gap,before))
    contact=report.get('first_finger_contact') or {};deflection=contact.get('deflection_m') or []
    balanced=bool(len(deflection)==2 and min(deflection)>.0005 and max(deflection)/min(deflection)<3.)
    first_large_close=next((row['time_s'] for row in all_tool_rows if gap(row)<first_gap-.02),None)
    closure_after_contact=bool(first_large_close is not None and contact.get('time_s') is not None and first_large_close>=contact['time_s']-.067)
    def opening_sync(rows):
     f0,f1=finger(rows[0]),max(map(finger,rows));g0,g1=gap(rows[0]),max(map(gap,rows))
     finger90=next(row['time_s'] for row in rows if finger(row)>=f0+.9*(f1-f0))
     tong90=next(row['time_s'] for row in rows if gap(row)>=g0+.9*(g1-g0))
     max_lead=max((finger(row)-f0)/max(1e-6,f1-f0)-(gap(row)-g0)/max(1e-6,g1-g0) for row in rows)
     return {'finger_to_tong_90pct_delay_s':float(tong90-finger90),
       'max_finger_progress_lead_fraction':float(max_lead),
       'passed':bool(tong90-finger90<=.15 and max_lead<=.2)}
    initial_sync=opening_sync(opening)
    release_sync=opening_sync(grouped['open_spring_tongs']) if grouped['open_spring_tongs'] else None
    sync_passed=initial_sync['passed'] and (release_sync['passed'] if release_sync else a.stop_after_tool_open)
    report['tool_naturalness']={'initial_tip_gap_m':first_gap,'precontact_min_tip_gap_m':precontact_min,
      'first_large_closure_s':first_large_close,'both_finger_contact_s':contact.get('time_s'),
      'contact_deflection_balance':balanced,'closure_after_both_contact':closure_after_contact,
      'finger_to_tong_opening_delay_90pct_s':initial_sync['finger_to_tong_90pct_delay_s'],
      'opening_sync':{'pickup':initial_sync,'release':release_sync},
      'clear_jaw_aperture_m':report.get('clear_jaw_aperture_m'),
      'passed':bool(first_gap>=.12 and precontact_min>=first_gap-.005 and balanced and closure_after_contact and sync_passed)}
    (a.out/'tool_naturalness.json').write_text(json.dumps(report['tool_naturalness'],indent=2)+'\n')
    if rc==0 and not a.stop_after_tool_open and not report['tool_naturalness']['passed']:rc=2
   except Exception as exc:
    report['tool_stability']={'passed':False,'error':str(exc)};rc=1
  if video_index:video_index.close()
  if observation_trace:
   try:observation_trace.close()
   except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
  if modalities:
   try:report['data_validation']=modalities.close(cap['frame'],report['camera_videos'])
   except Exception as exc:report['data_validation']={'passed':False,'error':str(exc)};rc=1
  if captures and not a.preview_only:
   try:
    from shared_runtime.multi_camera_capture import validate_camera_videos
    report['camera_validation']={'passed':True,'decoded_frames':validate_camera_videos(a.out,report,cap['frame'],fps=CAM['fps'],include_third_person=True)}
   except Exception as exc:report['camera_validation']={'passed':False,'error':str(exc)};rc=1
  report['exit_code']=rc
  if not a.stop_after_tool_open and report.get('data_validation',{}).get('passed') and report.get('camera_validation',{}).get('passed'):
   try:
    (a.out/'scene_config_used.yml').write_text(yaml.safe_dump(SC,sort_keys=False))
    report['frames']=cap['frame']
    save()
    from validate_icl017_storage_v2 import validate_storage
    report['storage_validation']=validate_storage(a.out)
    from franka_config.t32_json import align_episode,validate_json
    align_episode(a.out)
    report.update(json.loads((a.out/'result.json').read_text()))
    report['json_validation']=validate_json(a.out)
    report['output_complete']=bool(report['storage_validation']['passed'] and report['json_validation']['passed'])
    report['episode_bundle']=dict(passed=report['output_complete'],directory=str(a.out),
        format='five_mp4_plus_synchronized_parquet',observation_frames=cap['frame'],
        action_rows=cap['frame'],action_dimension=18)
   except Exception as exc:report['export_error']=str(exc);rc=1;report['exit_code']=rc
  report['accepted']=bool(rc==0 and report.get('independent_task_success') and report.get('tool_stability',{}).get('passed') and report.get('tool_naturalness',{}).get('passed') and report.get('data_validation',{}).get('passed') and report.get('camera_validation',{}).get('passed'))
  report['exit_code']=rc
  report['writers_closed']=not bool(report.get('close_errors'))
  report['frames']=cap['frame']
  (a.out/'writers_closed.json').write_text(json.dumps(dict(
      frames=cap['frame'],errors=report.get('close_errors',[]),
      all_managed_writers_closed=report['writers_closed']))+chr(10))
  save()
  ready=a.out/'shutdown_ready.json'
  pending=a.out/'shutdown_ready.json.tmp'
  pending.write_text(json.dumps({'exit_code':rc,'all_managed_writers_closed':not bool(report.get('close_errors')),'report_saved':True})+'\n');pending.replace(ready)
  # RGB/depth and all writers were synchronously closed and checked above.
  # No asynchronous Replicator writer is in use; its orchestrator can otherwise wait indefinitely.
  if app:app.close(wait_for_replicator=False,skip_cleanup=True)
 return rc

if __name__=='__main__':raise SystemExit(main())
