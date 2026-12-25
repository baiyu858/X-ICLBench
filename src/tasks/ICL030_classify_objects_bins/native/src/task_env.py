"""ICL030 inherits the official category-to-basket reward implementation."""
import json
from pathlib import Path
from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.classify_objects_by_language import ClassifyObjectsByLanguageCommon

class icl030_classify_objects_bins(ClassifyObjectsByLanguageCommon, TaskEnv):
    def reset(self,seed=None,options=None):
        super().reset(seed=seed,options=options)
        from isaaclab.sim.schemas.schemas import modify_rigid_body_properties
        from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
        spec=json.loads((Path(__file__).resolve().parents[2]/'configs/asset_physics.json').read_text())
        self.asset_physics_report={'profile':spec['profile'],'objects':{}}
        if spec.get('container_collision_mode')=='analytic_walls_final':
            from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
            self.asset_physics_report['container_collision_mode']='analytic_walls_final'
            self.asset_physics_report['containers']={}
            for obj in self.scene_manager.get_objects(env_ids=[0],object_type='geometry').values():
                label=str(obj.instance_config.get('label',''))
                if not label.startswith('basket'):continue
                root=self.scene_manager.stage.GetPrimAtPath(obj.prim_path)
                disabled=[]
                for prim in Usd.PrimRange(root):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False);disabled.append(str(prim.GetPath()))
                walls=[('bottom',[0,0,-.0355],[.252,.168,.006]),
                       ('left',[-.122,0,0],[.008,.168,.077]),('right',[.122,0,0],[.008,.168,.077]),
                       ('front',[0,-.08,0],[.236,.008,.077]),('back',[0,.08,0],[.236,.008,.077])]
                for tag,center,dims in walls:
                    cube=UsdGeom.Cube.Define(self.scene_manager.stage,obj.prim_path+'/ICL030Collision/'+tag)
                    cube.CreateSizeAttr(1.);cube.AddTranslateOp().Set(Gf.Vec3d(*center));cube.AddScaleOp().Set(Gf.Vec3f(*dims))
                    cube.CreateVisibilityAttr('invisible')
                    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
                    contact=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
                    contact.CreateContactOffsetAttr(.002);contact.CreateRestOffsetAttr(0.)
                self.asset_physics_report['containers'][label]={'disabled_native_colliders':disabled,'analytic_walls':walls,
                    'visual_mesh_preserved':True,'contact_offset_m':.002,'rest_offset_m':0.}
        quality=RigidBodyPropertiesCfg(solver_position_iteration_count=spec['solver_position_iteration_count'],
                                       solver_velocity_iteration_count=spec['solver_velocity_iteration_count'])
        for obj in self.scene_manager.get_objects(env_ids=[0],object_type='rigid').values():
            name=str(obj.instance_config.get('label',''))
            if not name.startswith(('cat','distractor_')):continue
            if name.startswith('cat1_') and spec.get('pen_collision_approximation')=='convexHull':
                from pxr import Usd,UsdGeom,UsdPhysics
                changed=[]
                for prim in Usd.PrimRange(self.scene_manager.stage.GetPrimAtPath(obj.prim_path)):
                    if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull');changed.append(str(prim.GetPath()))
                if not changed:raise RuntimeError('Missing native pen collision mesh')
                self.asset_physics_report.setdefault('pen_convex_hull_colliders',{})[name]=changed
            modify_rigid_body_properties(obj.prim_path,quality,self.scene_manager.stage)
            prim=self.scene_manager.stage.GetPrimAtPath(obj.prim_path)
            self.asset_physics_report['objects'][name]={key:prim.GetAttribute('physxRigidBody:'+key).Get()
                for key in ('solverPositionIterationCount','solverVelocityIterationCount')}
            if self.asset_physics_report['objects'][name]!={'solverPositionIterationCount':spec['solver_position_iteration_count'],
                                                         'solverVelocityIterationCount':spec['solver_velocity_iteration_count']}:
                raise RuntimeError('Task-asset numerical contact configuration did not apply: '+name)

    def gen_instruction(self, env_idx):
        return [json.loads((Path(__file__).resolve().parents[2]/'configs/task_spec.json').read_text())['instruction']]

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # The staged cuRobo expert uses physics steps, not the upstream policy horizon.
        self.step_lim=60000
