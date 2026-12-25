"""ICL011 source objects with canonical Franka hardware; one resident scene."""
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
from env.scene_manager.scene_manager import SceneManager
began=time.monotonic()
selected_case=globals().get('selected_case','clean/episode000')
effective=json.loads((TASK/'inputs/franka'/selected_case/'effective_scene.json').read_text())
bundle=load_task_bundle(config_path=Path(os.environ['FRANKA_CONFIG']));common=bundle['common'];r=common['robot']
assert common['_sha256']==effective['hardware_config_sha256']
REPO=Path(os.environ['ROBODOJO_ROOT']);layout=copy.deepcopy(effective['effective_layout'])
layout['Background']['category_name']=str(TASK/'assets/shared/Assets/Background/brown_photostudio_02_4k.hdr')
layout['Background']['texture_path']=layout['Background']['category_name']
head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist')
cfg=configure_render_sync(load_official_config(REPO,'plug_in_charger',0,0,camera_profile=head_profile,capture_depth=True))
cfg.sim.dt=.004;cfg.sim.use_fabric=True;cfg.sim.enable_scene_query_support=True
cfg.sim.render_interval=8
OmegaConf.update(cfg,'sim.frequency_settings',{'/app/runLoops/main/rateLimitFrequency':30},force_add=True)
cfg.task_env=OmegaConf.create({})
cfg.scene.Geometry=OmegaConf.create({})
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
cfg.scene.Table.scale=layout['Table']['scale'];cfg.scene.Table.default_pos=layout['Table']['default_pos']

from tasks.ICL011_plug_in_charger.collection_tools.expert.physics import task_object_physics
old_create=SceneManager.create_scene_object
bindings=effective['asset_bindings']
def create(manager,env_id,asset,prim,inst,pos,quat,scale):
 label=inst.get('label')
 if label in bindings:asset=bindings[label]['runtime_path'];inst['usd_path']=asset
 return old_create(manager,env_id,asset,prim,inst,pos,quat,scale)
SceneManager.create_scene_object=create
oldsetup=RobotManager._setup_planner
def setup_planner(manager,arm):
 arm.robot_name='franka_'+str(len(manager.robot_list)-1)
 manager.planner_scene_model=OmegaConf.create(planner_table(layout,arm.entity_origin_pose))
 return oldsetup(manager,arm)
RobotManager._setup_planner=setup_planner
class ChargerTask(TaskEnv):
 def run_reward(self):pass
 def gen_instruction(self,env_idx):return ['Grasp the charger, insert both blades into the socket, release, and return both arms home.']
install_native_robot_factory(common)
physics_result={}
try:
 with task_object_physics(physics_result):env=ChargerTask(cfg,app)
finally:
 SceneManager.create_scene_object=old_create;RobotManager._setup_planner=oldsetup
stage=env.scene_manager.stage
if not stage.GetPrimAtPath('/OmniverseKit_Persp'):UsdGeom.Camera.Define(stage,'/OmniverseKit_Persp')
source_color=effective.get('source_table_visual_overrides',{}).get('color_rgb')
SceneManager.create_scene_object=create
try:
 with task_object_physics(physics_result):reset_official_environment(env,layout,0,table_color=source_color)
finally:
 SceneManager.create_scene_object=old_create
for p in stage.Traverse():
 if p.IsA(UsdLux.DomeLight):UsdLux.DomeLight(p).GetTextureFileAttr().Set(Sdf.AssetPath(layout['Background']['texture_path']))
install_gripper_name_fix(env.robot_manager);apply_native_home(env,common,['left','right'])
from franka_config.level_table_stand import ensure_level_head_camera_stand
stand=ensure_level_head_camera_stand(stage,common)
# Preserve the exact published MDLs/textures while removing network loads.
http_prefix='https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/'
for prim in stage.Traverse():
 for attr in prim.GetAttributes():
  value=attr.Get()
  if isinstance(value,Sdf.AssetPath) and value.path.startswith(http_prefix):
   local=TASK/'assets/shared/runtime_materials'/value.path.removeprefix(http_prefix)
   if local.is_file():
    attr.Set(Sdf.AssetPath(str(local)))
   else:
    print('Using the authored material reference:',value.path,flush=True)

rm=env.robot_manager;robots=dict(zip(('left','right'),rm.robot_list));home={s:np.asarray(rm.get_joint(ro)[0]).copy() for s,ro in robots.items()};targets=copy.deepcopy(home);grips={s:.04 for s in robots}
rigid={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
from tasks.ICL011_plug_in_charger.collection_tools.expert.physics import configure_compound_body
physics_result['after_official_reset']={name:configure_compound_body(stage,o.prim_path) for name,o in rigid.items()}
import torch
env.sim_step(render=False);torch.cuda.synchronize()
print('ICL011_INITIALIZED',time.monotonic()-began,list(rigid),physics_result,flush=True)

for name,obj in rigid.items():
 root=stage.GetPrimAtPath(obj.prim_path);api=PhysxSchema.PhysxRigidBodyAPI.Apply(root);api.CreateSolverPositionIterationCountAttr(64);api.CreateSolverVelocityIterationCountAttr(16)
 for child in Usd.PrimRange(root):
  if child.HasAPI(UsdPhysics.CollisionAPI):
   collision=PhysxSchema.PhysxCollisionAPI.Apply(child);collision.CreateRestOffsetAttr(0.);collision.CreateContactOffsetAttr(.00005)
   if UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get()=='sdf':PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(child).CreateSdfResolutionAttr(512)

from pxr import UsdShade
table=env.scene_manager._tables[0];tp=stage.GetPrimAtPath(table.prim_path);tf=UsdGeom.Xformable(tp).ComputeLocalToWorldTransform(Usd.TimeCode.Default());translation=list(tf.ExtractTranslation());actual_scale=np.asarray(table.get_local_scale()).tolist()
material=UsdShade.MaterialBindingAPI(tp).ComputeBoundMaterial()[0];material_inputs={}
if material:
 for prim in Usd.PrimRange(material.GetPrim()):
  for attr in prim.GetAttributes():
   if attr.GetName().startswith('inputs:'):
    value=attr.Get();material_inputs[str(attr.GetPath())]=list(value) if isinstance(value,(Gf.Vec3f,Gf.Vec3d,Gf.Vec4f)) else str(value)
assert np.allclose(translation,layout['Table']['default_pos'],atol=1e-6),('source table position mismatch',translation)
assert np.allclose(actual_scale,layout['Table']['scale'],atol=1e-6),('source table dimensions mismatch',actual_scale)
table_quat=Gf.Transform(tf).GetRotation().GetQuat();table_quat_wxyz=[float(table_quat.GetReal())]+list(table_quat.GetImaginary())
assert np.allclose(table_quat_wxyz,layout['Table']['default_ori'],atol=1e-6)
actual_scene={'table':{'prim_path':table.prim_path,'position':translation,'scale':actual_scale,'quaternion_wxyz':table_quat_wxyz,'original_source':effective['source_layout']['Table'],'color_from_source_result':source_color,'bound_material':str(material.GetPath()) if material else None,'material_inputs':material_inputs,'source_table_exact_readback':True},'compound_body_readback':physics_result.get('after_official_reset'), 'source_case':selected_case,'physics_dt_s':env.dt,'hardware_config_sha256':common['_sha256'],'stand':stand}
(RUNTIME/'actual_scene.json').write_text(json.dumps(actual_scene,indent=2))

if source_color is not None:
 color_values=[v for k,v in material_inputs.items() if k.endswith('inputs:diffuseColor') and isinstance(v,list)]
 assert any(np.allclose(v,source_color,atol=1e-6) for v in color_values),('Source table material color mismatch',material_inputs)
