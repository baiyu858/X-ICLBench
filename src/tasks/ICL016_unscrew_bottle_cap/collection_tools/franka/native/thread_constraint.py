"""Source screw approximation, attached before native physics initialization."""
CAP_OFFSET=.104
THREAD_PATH='/World/ICL016ThreadPilot'
def attach_thread(stage,body,cap):
 from pxr import Gf,Sdf,UsdPhysics
 joint=UsdPhysics.RevoluteJoint.Define(stage,THREAD_PATH)
 joint.CreateBody0Rel().SetTargets([Sdf.Path(body)]);joint.CreateBody1Rel().SetTargets([Sdf.Path(cap)])
 joint.CreateAxisAttr('Z');joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,CAP_OFFSET));joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateCollisionEnabledAttr(False);joint.CreateJointEnabledAttr(True)
 return joint

def initialize_thread(env,row):
 from pxr import UsdPhysics
 stage=env.scene_manager.stage;prim=stage.GetPrimAtPath(THREAD_PATH)
 assert prim,'Thread must be attached during native rigid creation before PhysX starts'
 objects={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()};joint=UsdPhysics.RevoluteJoint(prim)
 assert str(joint.GetBody0Rel().GetTargets()[0])==objects['body'].prim_path
 assert str(joint.GetBody1Rel().GetTargets()[0])==objects['cap'].prim_path
 return dict(path=THREAD_PATH,source_method='revolute_thread_measured_angle_axial_feed',offset_m=CAP_OFFSET,feed_m_per_revolution=.007,physics_reinitialized=False)

def reset_bottle_scene(env,row,layout):
 import numpy as np
 from pxr import Gf
 from shared_runtime.official_environment import apply_table_color,CLEAN_TABLE_COLOR_RGB
 stage=env.scene_manager.stage;joint=stage.GetPrimAtPath(THREAD_PATH);joint.GetAttribute('physics:jointEnabled').Set(False)
 objects={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()};assert set(objects)=={'body','cap'}
 for group in layout['Rigid'].values():
  for spec in group:
   obj=objects[spec['label']];assert np.allclose(spec.get('scale',[1,1,1]),obj.scale)
   obj.default_pos=list(spec['default_pos']);obj.default_ori=list(spec['default_ori']);obj.instance_config.update(default_pos=obj.default_pos,default_ori=obj.default_ori)
   obj.apply_saved_pose()
 joint.GetAttribute('physics:localPos0').Set(Gf.Vec3f(0,0,CAP_OFFSET));joint.GetAttribute('physics:localPos1').Set(Gf.Vec3f(0));joint.GetAttribute('physics:jointEnabled').Set(True)
 table=env.scene_manager._tables[0];apply_table_color(stage,table.prim_path,CLEAN_TABLE_COLOR_RGB,table_object=table)
 return dict(reused_task_rigid_actors=2,reused_thread_joint=True,hard_physics_reset=False)
