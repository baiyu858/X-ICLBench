import sys
sys.path.insert(0,'@COMMON_FRANKA_ROOT@')
"""Build frozen ICL012 scene with public Franka hardware, once per resident worker."""
import copy,hashlib,json,time,os,carb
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


# Canonical loader remains authoritative; only its derived overlay cache is task-local.
from franka_config import wrist_visual as _wv
_wv._icl012_original_compose=getattr(_wv,'_icl012_original_compose',_wv.compose_robot_visual)
def _compose_on_data(source,camera,cache_root):
 return _wv._icl012_original_compose(source,camera,RUNTIME/'franka_wrist_visual')
_wv.compose_robot_visual=_compose_on_data
began=time.monotonic()
effective=json.loads((TASK/'inputs/franka'/globals().get('selected_case','clean/episode_000')/'effective_scene.json').read_text())
bundle=load_task_bundle(config_path=TASK/'configs/franka.yml');common=bundle['common'];r=common['robot']
assert common['_sha256']==effective['hardware_authority']['config_sha256']
assets=json.loads((TASK/'assets/shared/manifest.json').read_text());bindings={x['source']:str(TASK/'assets/shared'/x['runtime_path']) for x in assets['root_assets'] if x.get('runtime_path')}
layout=copy.deepcopy(effective['runtime_layout'])
REPO=Path(os.environ['ROBODOJO_ROOT'])
head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist')
cfg=configure_render_sync(load_official_config(REPO,'insert_tubes',0,0,camera_profile=head_profile,capture_depth=True))
# The native Franka articulation loader skips visual link instances with Fabric.
# Keep PhysX-to-USD transform writeback enabled for camera rendering.
cfg.sim.dt=.004;cfg.sim.use_fabric=False;cfg.sim.enable_scene_query_support=True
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
cfg.scene.Table=OmegaConf.create(layout['Table'])

# Bind the source MDL plus its vendored texture dependencies process-locally.
import env.scene_manager.objects.table as _table_module
import env.scene_manager.objects.ground as _ground_module
for _module in [_table_module,_ground_module]:
 _original_mdl=getattr(_module,'_icl012_original_mdl',_module.create_mdl_material)
 _module._icl012_original_mdl=_original_mdl
 def _local_mdl(path,*args,_original=_original_mdl,**kwargs):
  resolved=str(Path(path).resolve());return _original(bindings.get(resolved,bindings.get(str(path),path)),*args,**kwargs)
 _module.create_mdl_material=_local_mdl
from env.scene_manager.scene_manager import SceneManager
import env.scene_manager.objects.room as roommodule
oldroom=roommodule.Room.__init__
def room_init(self,prim_path=None,usd_path=None,instance_config=None):
 return oldroom(self,prim_path,bindings.get(str(Path(usd_path).resolve()),bindings.get(usd_path,usd_path)),instance_config)
roommodule.Room.__init__=room_init
oldcreate=SceneManager.create_scene_object
def create(manager,env_id,asset,prim,inst,pos,quat,scale):
 return oldcreate(manager,env_id,bindings.get(asset,asset),prim,inst,pos,quat,scale)
SceneManager.create_scene_object=create
from env.scene_manager.objects.background import Background
oldbg=Background.reset
def resetbg(self):
 self.inst_config['texture_path']=bindings['/autodl-fs/data/ouziyi/Assets/Background/brown_photostudio_02_4k.hdr'];return oldbg(self)
Background.reset=resetbg
# Give the two independent Franka planners distinct cache keys.
oldplanner=RobotManager._setup_planner
def setup_planner(manager,arm):
 arm.robot_name='franka_'+str(len(manager.robot_list)-1)
 manager.planner_scene_model=OmegaConf.create(planner_table(layout,arm.entity_origin_pose))
 return oldplanner(manager,arm)
RobotManager._setup_planner=setup_planner
class TubeTask(TaskEnv):
 def run_reward(self):pass
 def gen_instruction(self,env_idx):return ['Insert the three tubes into the rack one by one.']
install_native_robot_factory(common)
env=TubeTask(cfg,app)
if not __import__('omni.usd',fromlist=['']).get_context().get_stage().GetPrimAtPath('/OmniverseKit_Persp'):
 UsdGeom.Camera.Define(__import__('omni.usd',fromlist=['']).get_context().get_stage(),'/OmniverseKit_Persp')
reset_official_environment(env,layout,0,table_color=effective['source_table_color_rgb'])
install_gripper_name_fix(env.robot_manager);apply_native_home(env,common,['left','right'])
from franka_config.level_table_stand import ensure_level_head_camera_stand
stand=ensure_level_head_camera_stand(env.scene_manager.stage,common)
# Preserve exact original stand materials, resolving their online MDL dependencies locally.
_stand_files=json.loads((TASK/'reports/stand_materials_localized.json').read_text())
assert _stand_files['complete']
for _prim in env.scene_manager.stage.TraverseAll():
 for _attr in _prim.GetAttributes():
  if _attr.GetTypeName()!=Sdf.ValueTypeNames.Asset:continue
  _value=_attr.Get()
  if _value and _value.path in _stand_files['files']:
   _local=_stand_files['files'][_value.path];assert hashlib.sha256(Path(_local['path']).read_bytes()).hexdigest()==_local['sha256']
   _attr.Set(Sdf.AssetPath(_local['path']))

SceneManager.create_scene_object=oldcreate;roommodule.Room.__init__=oldroom;RobotManager._setup_planner=oldplanner
stage=env.scene_manager.stage;rm=env.robot_manager
robots=dict(zip(('left','right'),rm.robot_list));home={s:rm.get_joint(ro)[0].copy() for s,ro in robots.items()};targets=copy.deepcopy(home);grips={s:.04 for s in robots}
rigid={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
geometry={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
from run_t12_bimanual import repair_slot_geometry
slot_metadata=json.loads((TASK/'assets/shared/native/Object/RoboDojo/Geometry/test_tube_slot/00000/metadata.json').read_text())
rack_repair=repair_slot_geometry(stage,geometry['slot'].prim_path,slot_metadata)
import torch
env.sim.sim.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
env.sim_step(render=False);torch.cuda.synchronize()
render_transport={
 'mode':'physx_usd',
 'configured_fabric':bool(cfg.sim.use_fabric),
 'fabric_enabled':bool(env.sim.sim.is_fabric_enabled()),
 'usd_pose_writes':carb.settings.get_settings().get('/physics/updateToUsd'),
 'render_mode':getattr(env.sim.sim.render_mode,'name',str(env.sim.sim.render_mode)),
 'time':time.time(),
}
assert not render_transport['configured_fabric'] and not render_transport['fabric_enabled'],render_transport
assert render_transport['usd_pose_writes'] is True,render_transport
(RUNTIME/'robot_render_transport.json').write_text(json.dumps(render_transport,indent=2)+'\n')
print('INITIALIZED',time.monotonic()-began,'rigid',list(rigid),'geometry',list(geometry),flush=True)
