"""Official TaskEnv and reward primitives adapted to the five human-reference blocks."""
from pathlib import Path
import json
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
from packing import TARGETS

ROOT=Path(__file__).resolve().parents[1]

class icl028_pack_objects_into_box(TaskEnv):
    def __init__(self,config,app,**kwargs):
        super().__init__(config,app,**kwargs);self.reward_manager=RewardManager(self.num_envs);self.step_lim=60000

    def _post_setup_scene(self,sim):
        super()._post_setup_scene(sim);self.reward_manager.initialize(self)

    def reset(self,seed=None,options=None):
        super().reset(seed=seed,options=options);self.reward_manager.reset()
        from isaaclab.sim.schemas.schemas import modify_rigid_body_properties
        from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
        from pxr import Usd,UsdPhysics,PhysxSchema
        spec=json.loads((ROOT/'configs/asset_physics.json').read_text())
        quality=RigidBodyPropertiesCfg(solver_position_iteration_count=spec['solver_position_iteration_count'],solver_velocity_iteration_count=spec['solver_velocity_iteration_count'])
        self.asset_physics_report={'profile':spec['profile'],'dynamic_box':True,'objects':{}}
        for obj in self.scene_manager.get_objects(env_ids=[0],object_type='rigid').values():
            label=str(obj.instance_config.get('label',''))
            if label not in set(TARGETS)|{'pack_box'}:continue
            modify_rigid_body_properties(obj.prim_path,quality,self.scene_manager.stage)
            for prim in Usd.PrimRange(self.scene_manager.stage.GetPrimAtPath(obj.prim_path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    collider=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collider.CreateRestOffsetAttr(spec['rest_offset_m']);collider.CreateContactOffsetAttr(spec['contact_offset_m'])
            self.asset_physics_report['objects'][label]={'body_type':'dynamic','mass_kg':float(obj.instance_config['physics']['mass'])}

    def run_reward(self):
        rm=self.reward_manager
        rm.check([*[rm.is_pointA_in_B_functional_bbox(label_A=name,label_B='pack_box',B_functional_tag='box_bottom') for name in TARGETS],
                  rm.is_axis_up(label='pack_box',axis=[0,0,1]),rm.is_all_gripper_open(open_threshold=.8),rm.all_robot_back_to_origin()])

    def gen_instruction(self,env_idx):return [json.loads((ROOT/'configs/task_spec.json').read_text())['instruction']]

