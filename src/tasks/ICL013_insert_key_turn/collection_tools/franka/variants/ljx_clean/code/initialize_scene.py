"""Single Franka scene, source-authored padlock and open support geometry."""
import os,json,copy,time
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf,UsdLux
from omegaconf import OmegaConf
from franka_config import load_task_bundle,save_task_bundle,native_camera_profile,install_native_robot_factory,apply_native_home
from shared_runtime.official_environment import load_official_config,reset_official_environment,register_camera_type,CameraProfile
from shared_runtime.render_sync import configure_render_sync
from icl061_control import install_gripper_name_fix
from icl061_scene import planner_table
from env.environment.task_env import TaskEnv
from env.robot_manager.robot_manager import RobotManager
from isaacsim.core.prims import SingleRigidPrim
from icl059_launch import configure_native_asset_paths
TASK=Path(__file__).resolve().parents[1] if '__file__' in globals() and 'initialize_scene' in __file__ else TASK
RUNTIME=TASK/'runtime';source_case=globals().get('source_case','clean/episode000');source=TASK/'source/x5'/source_case
bundle=load_task_bundle(config_path=Path(os.environ["FRANKA_CONFIG"]));common=bundle['common'];r=common['robot'];effective=json.load(open(TASK/'inputs/franka'/source_case/'effective_scene.json'))
assert common['_sha256']==effective['hardware_authority']['sha256']
layout=copy.deepcopy(effective['effective_layout']);layout['Geometry']={}
assetroot=TASK/'assets/shared/Assets';configure_native_asset_paths(assetroot)
head=native_camera_profile(common,'head');wrist=native_camera_profile(common,'wrist')
cfg=configure_render_sync(load_official_config(Path(os.environ['ROBODOJO_ROOT']),'insert_key',0,0,camera_profile=head,capture_depth=True))
cfg.sim.dt=.004;cfg.sim.use_fabric=True;cfg.sim.enable_scene_query_support=True;cfg.sim.render_interval=8
OmegaConf.update(cfg,'sim.frequency_settings',{'/app/runLoops/main/rateLimitFrequency':30},force_add=True);cfg.task_env=OmegaConf.create({})
cfg.robot.robots=OmegaConf.create([dict(robot_type='arm',robot_name='franka',coupled=False,default_root_pos=r['arms'][s]['base_pos'],default_root_rot=r['arms'][s]['base_quat_wxyz'],need_planner=True,grasp_perfect_direction='top_down') for s in ['left','right']])
planner=yaml.safe_load((assetroot/'Robots/franka/curobo_tmp.yml').read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assetroot/'Robots/franka')));planner['robot_cfg']['kinematics']['asset_root_path']=str(assetroot/'Robots/franka')
plannerpath=RUNTIME/'franka_curobo.yml';plannerpath.write_text(yaml.safe_dump(planner));cfg.robot.planner_override_path=str(plannerpath);cfg.robot.support_surface_z_m=.765
cfg.robot.planner_scene_model=OmegaConf.create(planner_table(layout,r['arms']['left']['base_pos']+r['arms']['left']['base_quat_wxyz']))
for key in ['cam_left_wrist','cam_right_wrist']:
 if key in cfg.camera.annotator:del cfg.camera.annotator[key]
register_camera_type(head);register_camera_type(wrist)
for i,s in enumerate(['left','right']):
 name='cam_'+s+'_wrist';w=common['cameras']['wrist'];cfg.camera[name]=OmegaConf.create({'camera':{'type':wrist.camera_type,'mesh':'pinhole','mount_link':f'robot{i}/'+w['mount_link'],'pos':w['pos'],'ori':w['quat_wxyz']}})
 cfg.camera.annotator[name]=OmegaConf.create({'enabled':True,'rgb_capture':{'type':'rgb','device':'cpu'},'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
for name,f in common['cameras']['front'].items():
 profile=CameraProfile(position=tuple(f['pos']),quaternion_wxyz=tuple(f['quat_wxyz']),resolution=(640,480),focal_length_mm=f['focal_length_mm'],horizontal_aperture_mm=f['horizontal_aperture_mm'],vertical_aperture_mm=f['vertical_aperture_mm'],clipping_range_m=tuple(f['clipping_range_m']),fps=30,camera_name=name);register_camera_type(profile)
 cfg.camera[name]=OmegaConf.create({'camera':{'type':profile.camera_type,'mesh':'pinhole','pos':f['pos'],'ori':f['quat_wxyz']}});cfg.camera.annotator[name]=OmegaConf.create({'enabled':True,'rgb_capture':{'type':'rgb','device':'cpu'},'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
cfg.scene.Table.scale=layout['Table']['scale'];cfg.scene.Table.default_pos=layout['Table']['default_pos']
oldsetup=RobotManager._setup_planner
def setup(manager,arm):
 arm.robot_name='franka_'+str(len(manager.robot_list)-1);manager.planner_scene_model=OmegaConf.create(planner_table(layout,arm.entity_origin_pose));return oldsetup(manager,arm)
RobotManager._setup_planner=setup
from env.scene_manager.objects.background import Background
oldbackground=Background.reset
def exact_background(self):
 self.inst_config['texture_path']=str(assetroot/'Background/brown_photostudio_02_4k.hdr');return oldbackground(self)
Background.reset=exact_background
class KeyTask(TaskEnv):
 def gen_instruction(self,env_idx):return ['Hold padlock and key in separate hands; insert and turn clockwise to open; put down and return home.']
 def run_reward(self):pass
 def _setup_scene(self,sim):
  super()._setup_scene(sim)
  from source_contact import author
  self.source_contact_paths=author(self.scene_manager.stage,json.load(open(source/'result.json'))['gripper_contact'])
  for file,root in [('key_stand.usda','T13KeyStand'),('padlock_scene.usda','T13Padlock')]:
   layer=Sdf.Layer.FindOrOpen(str(source/file));assert layer
   if not Sdf.CopySpec(layer,'/'+root,self.scene_manager.stage.GetRootLayer(),'/World/'+root):raise RuntimeError('Source mechanism copy failed')
install_native_robot_factory(common)
import carb
carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
env=KeyTask(cfg,app)
if not env.scene_manager.stage.GetPrimAtPath('/OmniverseKit_Persp'):UsdGeom.Camera.Define(env.scene_manager.stage,'/OmniverseKit_Persp')
source_result=json.load(open(source/'result.json'));source_color=source_result['table_material_validation']['color_rgb']
reset_official_environment(env,layout,0,table_color=source_color);install_gripper_name_fix(env.robot_manager);apply_native_home(env,common,['left','right'])
from franka_config.level_table_stand import ensure_level_head_camera_stand
stand=ensure_level_head_camera_stand(env.scene_manager.stage,common);RobotManager._setup_planner=oldsetup;Background.reset=oldbackground
stage=env.scene_manager.stage
env.sim.sim.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
rm=env.robot_manager;robots=dict(zip(['left','right'],rm.robot_list));home={s:rm.get_joint(ro)[0].copy() for s,ro in robots.items()};targets=copy.deepcopy(home);grips={s:.04 for s in robots}
rigid={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
env.sim_step(render=False)
for name,part in [('slot','body'),('lock_core','core'),('shackle','shackle')]:
 rigid[name]=SingleRigidPrim(prim_path='/World/T13Padlock/'+part,name='icl013_'+part);rigid[name].initialize()
import torch
torch.cuda.synchronize()
for _ in range(20):env.sim_step(render=False)
print('ICL013_SCENE_INITIALIZED',source_case,flush=True)
# Read actual constructed tabletop and material; common table is not authoritative here.
from pxr import UsdShade
table_object=env.scene_manager._tables[0];table_prim=stage.GetPrimAtPath(table_object.prim_path)
box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(table_prim).ComputeAlignedRange()
actual_size=np.asarray(box.GetMax())-np.asarray(box.GetMin());actual_center=(np.asarray(box.GetMax())+np.asarray(box.GetMin()))/2
assert np.allclose(actual_size,layout['Table']['scale'],atol=2e-5),(actual_size,layout['Table']['scale'])
assert np.allclose(actual_center,layout['Table']['default_pos'],atol=2e-5),(actual_center,layout['Table']['default_pos'])
material=UsdShade.MaterialBindingAPI(table_prim).ComputeBoundMaterial()[0];shader_values=[]
for prim in Usd.PrimRange(material.GetPrim()):
 if prim.IsA(UsdShade.Shader):
  shader=UsdShade.Shader(prim);inp=shader.GetInput('diffuseColor')
  if inp:shader_values.append(list(inp.Get()))
assert any(np.allclose(v,source_color,atol=1e-7) for v in shader_values),shader_values
source_table_readback=dict(passed=True,source_episode=source_case,prim_path=str(table_prim.GetPath()),expected_geometry=layout['Table'],actual_size_m=actual_size.tolist(),actual_center_m=actual_center.tolist(),actual_material_path=str(material.GetPath()),actual_shader_diffuse_colors=shader_values,source_actual_color_rgb=source_color,source_result_sha256=__import__('hashlib').sha256((source/'result.json').read_bytes()).hexdigest(),policy='exact corresponding source tabletop')
(RUNTIME/'source_table_readback.json').write_text(json.dumps(source_table_readback,indent=2))

initial_rigid_poses={label:copy.deepcopy(obj.get_world_pose()) for label,obj in rigid.items()}

from source_contact import readback as contact_readback
(RUNTIME/'source_contact_readback.json').write_text(json.dumps(dict(source=source_case,source_policy=source_result['gripper_contact'],rows=contact_readback(rm,robots),authored_paths=env.source_contact_paths,runtime_material_verified=True,torsion_authored_before_physics=True),indent=2))

if source_case.startswith('hard/'):
 from hard_source_scene import apply_runtime
 apply_runtime(globals(),source_case)
