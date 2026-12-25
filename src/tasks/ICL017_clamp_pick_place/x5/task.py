"""ICL017 native TaskEnv, loaded through the shared task_factory interface."""
import os
import math
from env.environment.base_env import BaseEnv
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
from env.scene_manager.scene_manager import SceneManager
from env.scene_manager.objects.articulation import ArticulationObject
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
import numpy as np
import torch
from env.scene_manager.objects.rigid import RigidObject
import omni.kit.app

class ICL017RigidObject(RigidObject):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from pxr import PhysxSchema
        PhysxSchema.PhysxContactReportAPI.Apply(self.prim).CreateThresholdAttr(0.)

    def _apply_default_velocities(self):
        view=self._rigid_prim_view
        view.set_velocities(torch.zeros((1,6),device=view._device))

class ICL017ArticulationObject(ArticulationObject):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if os.environ.get('ICL017_TOOL_BENCH')=='1' or os.environ.get('ICL017_EXPERT')=='1':
            from pxr import PhysxSchema
            # Every tool link used as a contact sensor must own the report API
            # before PhysX is initialized, including the supporting hub.
            for side in ('left','right','hub'):
                PhysxSchema.PhysxContactReportAPI.Apply(self.stage.GetPrimAtPath(self.prim_path+'/'+side)).CreateThresholdAttr(0.)
    """Task-local compatibility for CUDA limits; original SDK code stays intact."""
    def _apply_default_velocities(self):
        view=self._articulation_view
        view.set_velocities(torch.zeros((1,6),device=view._device))

    def reset_drive_targets(self):
        # These are passive springs, not task-controlled motors. Never edit their USD targets while GPU physics runs.
        if self._capture_drive_targets()!=self.initial_drive_targets:
            raise RuntimeError("Passive spring rest targets changed unexpectedly")

    def initialize(self):
        self.physics_sim_view=SimulationManager.get_physics_sim_view()
        SingleArticulation.initialize(self,physics_sim_view=self.physics_sim_view)
        limits=self._articulation_view.get_dof_limits()
        if hasattr(limits,"detach"):limits=limits.detach().cpu().numpy()
        limits=np.asarray(limits)[0]
        self.lower_joint_positions=limits[:,0].copy()
        self.upper_joint_positions=limits[:,1].copy()
        initial=self.get_current_joint_positions()
        self.initial_joint_positions=initial.clone() if hasattr(initial,"clone") else initial.copy()
        self.initial_drive_targets=self._capture_drive_targets()
        # SDK set_joint_positions also replaces PD targets. Restore the asset
        # rest angles only during reset, then keep them constant during contact.
        rest=[math.radians(self.initial_drive_targets[self.prim_path+"/"+name]) for name in self.dof_names]
        self.initial_joint_positions=torch.tensor(rest,dtype=torch.float32,device=self._articulation_view._device)
        self.app=omni.kit.app.get_app()
        self.app.update()

class ICL017SceneManager(SceneManager):
    def instantiate_object_wrapper(self,obj_type,prim_path,usd_path,primitive_type,env_id,default_pos,default_ori,scale,inst_cfg):
        if obj_type=="articulation":
            return ICL017ArticulationObject(prim_path=prim_path,usd_path=usd_path,inst_config=inst_cfg,
                env_origin=self.sim.scene.env_origins[env_id],default_pos=default_pos,default_ori=default_ori,scale=scale)
        if obj_type=="rigid":
            return ICL017RigidObject(prim_path=prim_path,usd_path=usd_path,inst_config=inst_cfg,
                env_origin=self.sim.scene.env_origins[env_id],default_pos=default_pos,default_ori=default_ori,scale=scale)
        return super().instantiate_object_wrapper(obj_type,prim_path,usd_path,primitive_type,env_id,default_pos,default_ori,scale,inst_cfg)

class clamp_pick_place(TaskEnv):
    def __init__(self,config,app,**kwargs):
        self.reward_manager=RewardManager(config.sim.scene.num_envs)
        self.step_lim=12000
        self.contract_result={'success':False,'failure_reasons':['no_executed_episode']}
        super().__init__(config,app,**kwargs)
        self.scene_manager=ICL017SceneManager(self.num_envs,self.device,self.env_spacing,
            config.scene,config.task_env,use_fabric=self.use_fabric,seeds_per_env=self.env_seed_list)
        # Register this task's contract on its own parser instance only.
        self.reward_manager.func_parser.icl017_contract=lambda args:float(self.contract_result['success'])

    def _setup_scene(self,sim):
        super()._setup_scene(sim)
        import carb
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        if os.environ.get('ICL017_EXPERT')=='1':
            from pxr import UsdPhysics,PhysxSchema
            for prim in self.stage.Traverse():
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        if os.environ.get('ICL017_TOOL_BENCH')=='1':
            from tool_bench import prepare_stage
            prepare_stage(self.stage)

    def setup_sim_cfg(self,config):
        super().setup_sim_cfg(config)
        self.sim_cfg.sim.log_dir=os.environ["ICL017_LOG_DIR"]

    def _post_setup_scene(self,sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self,seed=None,options=None):
        super().reset(seed=seed,options=options)
        self.reward_manager.reset()
        self.contract_result={'success':False,'failure_reasons':['no_executed_episode']}

    def run_reward(self):
        self.reward_manager.check([('icl017_contract',{})])

    def close(self):
        # Close global physics before destroying individual tensor-backed objects.
        for manager in (self.capture_manager,self.camera_manager):
            try:manager.destroy()
            except Exception:pass
        self.robot_manager.close()
        BaseEnv.close(self)

    def gen_instruction(self,env_idx):
        from pathlib import Path
        import json
        profile_path=os.environ.get('ICL017_PROFILE_PATH')
        profile=json.loads(Path(profile_path).read_text()) if profile_path else {}
        if profile.get('reference_layout'):
            return ['从桌上拿起红色食品夹，按参考顺序将四个目标物放入各自指定的容器，最后把食品夹放回桌面。']
        return ['使用食品夹夹起绿色长条物，并将其放入绿色碗中。']
