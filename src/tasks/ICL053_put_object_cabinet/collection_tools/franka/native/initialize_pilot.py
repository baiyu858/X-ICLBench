import sys
sys.path.insert(0,'@COMMON_FRANKA_ROOT@')
"""Build frozen ICL053 scene with public Franka hardware, once per resident worker."""
import copy,hashlib,json,time,os
import numpy as np
import yaml
from pathlib import Path
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf,Sdf,UsdLux
from franka_config import load_task_bundle,save_task_bundle,native_camera_profile,install_native_robot_factory,apply_native_home,physics_dt
from shared_runtime.official_environment import load_official_config,reset_official_environment,register_camera_type,CameraProfile
from shared_runtime.render_sync import configure_render_sync
from icl061_scene import planner_table
from icl061_control import ICL061MetaControl,install_gripper_name_fix
from omegaconf import OmegaConf
from env.environment.task_env import TaskEnv
from env.robot_manager.robot_manager import RobotManager
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from cabinet_appearance import apply_cabinet_appearance

began=time.monotonic()
effective=json.loads((TASK/'inputs/franka'/globals().get('selected_case','clean/ICL053_episode_001')/'effective_scene.json').read_text())
sc=effective['runtime_source_scene_config'];cab=effective['cabinet'];block=sc['objects']['block']
if 'raw_half_extent_m' not in block:
 block=json.loads((TASK/'inputs/franka/clean/ICL053_episode_001/effective_scene.json').read_text())['runtime_source_scene_config']['objects']['block']
bundle=load_task_bundle(config_path=TASK/'configs/franka.yml');common=bundle['common'];r=common['robot']
assert common['_sha256']==effective['hardware_authority']['config_sha256']
REPO=Path(os.environ['ROBODOJO_ROOT'])
# Use native fixture records as schema, replacing values with frozen ICL053 inputs.
reference=json.loads((TASK/'configs/reference_layout.json').read_text())
layout={k:copy.deepcopy(reference[k]) for k in ('Room','Table','Ground','Background')}
layout['Room'].update(default_pos=sc['environment']['room']['default_pos'],default_ori=sc['environment']['room']['default_ori'],scale=sc['environment']['room']['scale'])
layout['Table'].update(default_pos=common['table']['center_m'],scale=common['table']['size_m'],default_ori=[1,0,0,0])
layout['Background'].update(category_name=sc['lights']['presets'][0]['texture'],texture_path=sc['lights']['presets'][0]['texture'],intensity=sc['lights']['presets'][0]['intensity'])
obj=copy.deepcopy(next(iter(reference['Rigid'].values()))[0]);h=block['raw_half_extent_m']*block['scale']
obj.update(category='small_cube',category_idx=0,label='target',default_pos=[*block['pos_xy'],.765+h+.001],default_ori=[1,0,0,0],scale=[block['scale']]*3,relative_plane='Table',physics={'type':'rigid','mass':block['mass_kg'],'static_friction':1.,'dynamic_friction':.8,'restitution':0},visual={'color':block['color']})
layout['Rigid']={'small_cube':[obj]};layout['Geometry']={}
head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist')
cfg=configure_render_sync(load_official_config(REPO,'push_T',0,0,camera_profile=head_profile,capture_depth=True))
cfg.sim.dt=.004;cfg.sim.device='cpu';cfg.sim.use_fabric=False;cfg.sim.enable_scene_query_support=True
cfg.sim.render_interval=8
OmegaConf.update(cfg,'sim.frequency_settings',{'/app/runLoops/main/rateLimitFrequency':30},force_add=True)
cfg.task_env=OmegaConf.create({})
cfg.robot.robots=OmegaConf.create([{'robot_type':'arm','robot_name':'franka','coupled':False,'default_root_pos':r['arms'][side]['base_pos'],'default_root_rot':r['arms'][side]['base_quat_wxyz'],'need_planner':True,'grasp_perfect_direction':'top_down'} for side in ('left','right')])
assetroot=Path(os.environ['ROBODOJO_ASSET_ROOT'])
planner=yaml.safe_load((assetroot/'Robots/franka/curobo_tmp.yml').read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assetroot/'Robots/franka')))
planner['robot_cfg']['kinematics']['asset_root_path']=str(assetroot/'Robots/franka')
plannerpath=RUNTIME/'franka_curobo.yml';plannerpath.write_text(yaml.safe_dump(planner));cfg.robot.planner_override_path=str(plannerpath)
cfg.robot.support_surface_z_m=.765
cfg.robot.planner_scene_model=OmegaConf.create(planner_table(layout,r['arms']['left']['base_pos']+r['arms']['left']['base_quat_wxyz']))
for key in ('cam_left_wrist','cam_right_wrist'):
 if key in cfg.camera.annotator:del cfg.camera.annotator[key]
register_camera_type(head_profile);register_camera_type(wrist_profile)
for index,side in enumerate(('left','right')):
 name='cam_'+side+'_wrist';w=r and common['cameras']['wrist']
 cfg.camera[name]=OmegaConf.create({'camera':{'type':wrist_profile.camera_type,'mesh':'pinhole','mount_link':f'robot{index}/'+w['mount_link'],'pos':w['pos'],'ori':w['quat_wxyz']}})
 cfg.camera.annotator[name]=OmegaConf.create({'enabled':True,'rgb_capture':{'type':'rgb','device':'cpu'},'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
for name,f in common['cameras']['front'].items():
 profile=CameraProfile(position=tuple(f['pos']),quaternion_wxyz=tuple(f['quat_wxyz']),resolution=(640,480),focal_length_mm=f['focal_length_mm'],horizontal_aperture_mm=f['horizontal_aperture_mm'],vertical_aperture_mm=f['vertical_aperture_mm'],clipping_range_m=tuple(f['clipping_range_m']),fps=30,camera_name=name)
 register_camera_type(profile)
 cfg.camera[name]=OmegaConf.create({'camera':{'type':profile.camera_type,'mesh':'pinhole','pos':f['pos'],'ori':f['quat_wxyz']}})
 cfg.camera.annotator[name]=OmegaConf.create({'enabled':True,'rgb_capture':{'type':'rgb','device':'cpu'},'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
cfg.scene.Table.scale=common['table']['size_m'];cfg.scene.Table.default_pos=common['table']['center_m']
# Bind source assets process-locally. Shared assets and checkouts remain unchanged.
from env.scene_manager.scene_manager import SceneManager
import env.scene_manager.layout_manager as lm_module
original_metadata=getattr(lm_module,'_icl053_original_metadata',lm_module.load_object_metadata)
lm_module._icl053_original_metadata=original_metadata
def metadata_loading(modeldir,index,_original=original_metadata):
 if Path(modeldir).name=='small_cube':
  data=json.loads((TASK/'assets/shared/metadata/small_cube_00000.json').read_text());return {k:data.get(k,{}) for k in ('physics','visual','geometry','active','passive')}
 return _original(modeldir,index)
lm_module.load_object_metadata=metadata_loading
old_create=getattr(SceneManager,'_icl053_original_create',SceneManager.create_scene_object)
SceneManager._icl053_original_create=old_create
room=effective['runtime_source_scene_config']['environment']['room']['usd']
def create(manager,env_id,asset,prim,inst,pos,quat,scale,_original=old_create):
 if inst.get('label')=='target':asset=block['usd'];inst['usd_path']=asset
 return _original(manager,env_id,asset,prim,inst,pos,quat,scale)
SceneManager.create_scene_object=create
# Room path is recomputed by layout manager; intercept the final constructor instead.
import env.scene_manager.objects.room as roommodule
old_room_init=getattr(roommodule.Room,'_icl053_original_init',roommodule.Room.__init__)
roommodule.Room._icl053_original_init=old_room_init
def room_init(self,prim_path=None,usd_path=None,instance_config=None,_original=old_room_init):
 return _original(self,prim_path,room,instance_config)
roommodule.Room.__init__=room_init
cached_planners=globals().get('cached_planners',{})
oldsetup=getattr(RobotManager,'_icl053_original_setup',RobotManager._setup_planner)
RobotManager._icl053_original_setup=oldsetup
def setup_planner(manager,arm,_original=oldsetup):
 arm.robot_name='franka_'+str(len(manager.robot_list)-1)
 if arm.robot_name in cached_planners:
  manager.planner[arm.robot_name]=cached_planners[arm.robot_name];manager.ik_solver[arm.robot_name]=cached_planners[arm.robot_name];return
 from cabinet_planning import scene_model
 manager.planner_scene_model=OmegaConf.create(scene_model(layout,cab,arm.entity_origin_pose))
 return _original(manager,arm)
RobotManager._setup_planner=setup_planner

class CabinetTask(TaskEnv):
 def setup_physics(self,sim):
  from omni.physx import acquire_physx_interface
  self.physics_interface=acquire_physx_interface()
  self.physics_interface.overwrite_gpu_setting(0)
  self.physics_context=sim.sim.get_physics_context()
 def run_reward(self):pass
 def gen_instruction(self,env_idx):return ['Open the second drawer, place the green cube inside, and close the drawer.']
 def _setup_scene(self,sim):
  super()._setup_scene(sim)
  stage=__import__('omni.usd',fromlist=['']).get_context().get_stage()
  root=add_reference_to_stage(cab['usd'],'/World/Fixture');xf=UsdGeom.Xformable(root)
  xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*cab['pos_xy'],.767+.8032590483865325*cab['scale_z']));xf.AddRotateZOp().Set(cab['rotate_z_deg']);xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(cab['scale_xy'],cab['scale_xy'],cab['scale_z']))
  for p in Usd.PrimRange(root):
   if p.HasAPI(UsdPhysics.RigidBodyAPI):
    UsdPhysics.MassAPI.Apply(p).CreateMassAttr(cab['body_mass_kg'] if p.GetName() in ('base','link_0') else cab['drawer_mass_kg'])
   if p.IsA(UsdPhysics.PrismaticJoint):
    p.GetAttribute('physics:upperLimit').Set(.6600000262260437*cab['scale_xy']);drive=UsdPhysics.DriveAPI.Apply(p,'linear');drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(0.);drive.CreateDampingAttr(cab['slide_damping']);drive.CreateMaxForceAttr(cab['slide_max_force'])
  # Preserve the reference loading's finite collision floors. Original floors are zero-thickness planes.
  source_stage=Usd.Stage.Open(cab['usd']);bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']);rawroot=source_stage.GetDefaultPrim()
  xc=UsdGeom.XformCache();rootworld=xc.GetLocalToWorldTransform(root)
  for link in ('link_1','link_2','link_3'):
   top={'link_1':-.73584798,'link_2':-.19768298,'link_3':.34048203}[link]
   lo=np.array([-.36757298,-.36372098,top-.01/cab['scale_z']]);hi=np.array([.36217301,.36602502,top])
   floor=UsdGeom.Cube.Define(stage,'/World/Fixture/'+link+'/icl053_floor');floor.CreateSizeAttr(2.)
   transform=Gf.Matrix4d().SetScale(Gf.Vec3d(*((hi-lo)/2)))*Gf.Matrix4d().SetTranslate(Gf.Vec3d(*((hi+lo)/2)))*rootworld*xc.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Fixture/'+link)).GetInverse()
   floor.AddTransformOp().Set(transform);UsdPhysics.CollisionAPI.Apply(floor.GetPrim());UsdGeom.Imageable(floor).MakeInvisible()
  empty=stage.GetPrimAtPath('/World/Fixture/base/visuals')
  if empty:empty.SetActive(False)
  apply_cabinet_appearance(stage,'/World/Fixture',cab['appearance'],RUNTIME)
  # Fix the complete hard-body topology before PhysX tensor views/CUDA graphs.
  import hard_runtime_pool
  self._icl053_precomposed_hard_pool=(hard_runtime_pool.compose_pool(TASK,selected_case) if selected_case.startswith('hard/') else None)

from env.scene_manager.objects.background import Background
_original_background_reset=getattr(Background,'_icl053_original_reset',Background.reset)
Background._icl053_original_reset=_original_background_reset
def exact_background(self,_original=_original_background_reset):
 self.inst_config['texture_path']=sc['lights']['presets'][0]['texture']
 return _original(self)
Background.reset=exact_background
install_native_robot_factory(common)
import carb
carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
env=CabinetTask(cfg,app)
if not __import__('omni.usd',fromlist=['']).get_context().get_stage().GetPrimAtPath('/OmniverseKit_Persp'):
 UsdGeom.Camera.Define(__import__('omni.usd',fromlist=['']).get_context().get_stage(),'/OmniverseKit_Persp')
reset_official_environment(env,layout,0)
for p in env.scene_manager.stage.Traverse():
 if p.IsA(UsdLux.DomeLight):UsdLux.DomeLight(p).GetTextureFileAttr().Set(Sdf.AssetPath(sc['lights']['presets'][0]['texture']))
install_gripper_name_fix(env.robot_manager);apply_native_home(env,common,['left','right'])
from franka_config.level_table_stand import ensure_level_head_camera_stand
stand=ensure_level_head_camera_stand(env.scene_manager.stage,common)
SceneManager.create_scene_object=old_create;roommodule.Room.__init__=old_room_init;RobotManager._setup_planner=oldsetup
stage=env.scene_manager.stage
fixture=SingleArticulation('/World/Fixture',name='cabinet');fixture.initialize()
rm=env.robot_manager;robots=dict(zip(('left','right'),rm.robot_list));home={s:rm.get_joint(ro)[0].copy() for s,ro in robots.items()};targets=copy.deepcopy(home);grips={s:.04 for s in robots}
rigid={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
print('INITIALIZED',time.monotonic()-began,'DOFS',fixture.dof_names,fixture.get_joint_positions(),flush=True)
# The stand is composed after env.reset() has started PhysX. Complete one
# physics update before issuing any articulation-root relocation. Without this
# boundary the first layout switch reproducibly poisons the GPU PhysX context.
# This is pre-recording warm-up; source poses are restored by select_clean.
import torch
env.sim_step(render=False)
torch.cuda.synchronize()
print('INITIALIZATION_PHYSICS_BARRIER_COMPLETE',flush=True)
