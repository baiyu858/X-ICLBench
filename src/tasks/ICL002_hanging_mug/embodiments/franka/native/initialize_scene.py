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
 report['table_visual']=apply_table_appearance(stage,'/World/Table',SC['table_appearance'],a.out,texture_path=SC['table_texture_source'])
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
 obj=cls(prim_path='/World/envs/env_0/Task/'+name+'/'+(f'mug_{spec["category_idx"]}_0' if name=='mug0' else 'cup_holder_0_0'),usd_path=spec['usd'],inst_config={'physics':physics,'visual':spec.get('visual',{})},env_origin=[0.,0.,0.],default_pos=tuple(spec['pos']),default_ori=tuple(spec['quat']),scale=tuple(spec.get('scale',[1.,1.,1.])))
 if name=='mug0':bodies[name]=obj
 else:fixtures[name]=obj

clutter_bodies=spawn_clutter(stage,SC)
clutter_guard=ClutterGuard(clutter_bodies)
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
from hard_support import verify_scene
report['scene_readback']=verify_scene(stage,SC,common)
(a.out/'scene_readback.json').write_text(json.dumps(report['scene_readback'],indent=2)+'\n')
save()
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
