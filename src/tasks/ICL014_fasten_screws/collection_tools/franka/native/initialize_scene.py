import sys
sys.path.insert(0,'@COMMON_FRANKA_ROOT@')
import copy,hashlib,json,time,os
import numpy as np
import yaml
from pathlib import Path
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf,Sdf,UsdLux
from franka_config import load_task_bundle,save_task_bundle,native_camera_profile,install_native_robot_factory,apply_native_home
from shared_runtime.official_environment import load_official_config,reset_official_environment,register_camera_type,CameraProfile
from shared_runtime.render_sync import configure_render_sync
from icl061_scene import planner_table
from icl061_control import ICL061MetaControl,install_gripper_name_fix
from omegaconf import OmegaConf
from env.environment.task_env import TaskEnv
from env.robot_manager.robot_manager import RobotManager
began=time.monotonic()
effective=json.loads((TASK/'inputs/franka'/selected_case/'effective_scene.json').read_text())
bundle=load_task_bundle(config_path=TASK/'configs/franka.yml');common=bundle['common'];r=common['robot']
assert common['_sha256']==effective['franka_config_sha256']
layout=copy.deepcopy(effective['effective_layout'])
common['table'].update(size_m=layout['Table']['scale'],center_m=layout['Table']['default_pos'])
for inst in layout['Rigid']['factory_nut']:
 for key in ['static_friction','dynamic_friction']:inst['physics'].setdefault(key,inst['physics']['friction'])
REPO=Path(os.environ['ROBODOJO_ROOT'])
head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist')
cfg=configure_render_sync(load_official_config(REPO,'fasten_screws',0,0,camera_profile=head_profile,capture_depth=True))
cfg.sim.dt=.004;cfg.sim.use_fabric=True;cfg.sim.enable_scene_query_support=True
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
cfg.scene.Table.scale=layout['Table']['scale'];cfg.scene.Table.default_pos=layout['Table']['default_pos']

from env.scene_manager.scene_manager import SceneManager
old_create=SceneManager.create_scene_object
def create(manager,env_id,asset,prim,inst,pos,quat,scale):
 category=inst.get('category');idx=int(inst.get('category_idx',0))
 if category in ('factory_nut','factory_bolt'):
  kind='Rigid' if category=='factory_nut' else 'Geometry'
  asset=str(TASK/'assets/shared/Assets/Object/RoboDojo'/kind/category/f'{idx:05d}'/'object.usdz');inst['usd_path']=asset
  ph=inst.setdefault('physics',{})
  for key in ['static_friction','dynamic_friction']:ph.setdefault(key,ph.get('friction',.25))
 return old_create(manager,env_id,asset,prim,inst,pos,quat,scale)
SceneManager.create_scene_object=create
oldsetup=RobotManager._setup_planner
def setup_planner(manager,arm):
 arm.robot_name='franka_'+str(len(manager.robot_list)-1)
 manager.planner_scene_model=OmegaConf.create(planner_table(layout,arm.entity_origin_pose))
 return oldsetup(manager,arm)
RobotManager._setup_planner=setup_planner
class FastenTask(TaskEnv):
 def run_reward(self):pass
 def gen_instruction(self,env_idx):return ['Insert and tighten each nut onto the bolt of the same color.']
install_native_robot_factory(common)
import carb
carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
import capture_lifecycle
capture_lifecycle.install()
env=FastenTask(cfg,app)
reset_official_environment(env,layout,312)
install_gripper_name_fix(env.robot_manager);apply_native_home(env,common,['left','right'])
from franka_config.level_table_stand import ensure_level_head_camera_stand
stand_common=copy.deepcopy(common)
stand_common['camera_stand']['usd']=str(TASK/'assets/shared/localized_hardware/camera_stand.usdc')
stand=ensure_level_head_camera_stand(env.scene_manager.stage,stand_common)
(RUNTIME/'stand_asset_resolution.json').write_text((TASK/'reports/stand_asset_localization.json').read_text())
SceneManager.create_scene_object=old_create;RobotManager._setup_planner=oldsetup
stage=env.scene_manager.stage;rm=env.robot_manager
robots=dict(zip(('left','right'),rm.robot_list));home={s:np.asarray(rm.get_joint(ro)[0]).copy() for s,ro in robots.items()};targets=copy.deepcopy(home);grips={s:.04 for s in robots}
rigid={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
geometry={o.instance_config.get('label'):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
import torch
env.sim_step(render=False);torch.cuda.synchronize()
print('ICL014_INITIALIZED',list(rigid),list(geometry),time.monotonic()-began,flush=True)

# Preserve MDL source bytes, while removing HTTP from the rendering dependency path.
localized_materials=[]
for prim in stage.Traverse():
 for attr in prim.GetAttributes():
  if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
   v=attr.Get()
   if v and v.path.startswith(('https://','http://')):
    local=TASK/'assets/shared/http'/v.path.split('://',1)[1]
    if not local.is_file():raise FileNotFoundError('Unlocalized HTTP dependency '+v.path)
    localized_materials.append({'prim':str(prim.GetPath()),'attribute':attr.GetName(),'source':v.path,'local':str(local),'sha256':hashlib.sha256(local.read_bytes()).hexdigest()});attr.Set(Sdf.AssetPath(str(local)))
(RUNTIME/'localized_materials.json').write_text(json.dumps(localized_materials,indent=2))
print('HTTP_MATERIALS_LOCALIZED',len(localized_materials),flush=True)
