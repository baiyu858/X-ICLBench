"""Task-local single-target adapter; public cuRobo environment remains unchanged.

The task uses plan_path, plan_joint and IK only. The upstream initializer also
warms an unused ten-target batch planner, which failed reproducibly on source021.
Keep upstream robot/world/self-collision configs and public single-target methods.
"""
from copy import deepcopy
import numpy as np
import torch
import yaml
from env.planner_manager.curobo_planner import (
    CuroboPlanner, DeviceCfg, MotionPlanner, InverseKinematics, ToolPoseCriteria,
    JointState, GoalToolPose,
)

UPSTREAM_INITIALIZER_SHA256 = '232ae50fef0270a33468ba8fcf94d06d078daa0f4cccdb3157a732d0f1e7af60'

class SingleTargetCuroboPlanner(CuroboPlanner):
    backend_variant = 'single_target_no_unused_batch_v1'
    def __init__(
        self,
        robot_origin_pose,
        active_joints_name,
        all_joints,
        dt=None,
        yml_path=None,
        table_height=0.74,
        compute_device=None,
        scene_model=None,
    ):
        if yml_path is not None:
            self.yml_path = yml_path
        else:
            raise ValueError("[Planner.py]: CuroboPlanner yml_path is None!")
        self.dt = dt
        self.robot_origin_pose = robot_origin_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        # translate from baselink to arm's base
        with open(self.yml_path) as f:
            yml_data = yaml.safe_load(f)
        self.frame_bias = yml_data["planner"]["frame_bias"]

        self.robot_cfg, self.scene_model = self._build_robot_and_scene_cfg(yml_data, table_height)
        if scene_model is not None:
            self.scene_model = deepcopy(scene_model)
        cspace_cfg = self.robot_cfg["robot_cfg"]["kinematics"].get("cspace", {})
        self.cspace_joint_names = list(cspace_cfg.get("joint_names", list(self.active_joints_name)))
        retract_config = cspace_cfg.get("default_joint_position", None)
        if retract_config is None:
            self.cspace_retract_config = np.zeros(len(self.cspace_joint_names), dtype=np.float32)
        else:
            self.cspace_retract_config = np.asarray(retract_config, dtype=np.float32).reshape(-1)
        if self.cspace_retract_config.shape[0] != len(self.cspace_joint_names):
            raise ValueError(
                "curobo cspace config mismatch: "
                f"{self.cspace_retract_config.shape[0]} retract values for "
                f"{len(self.cspace_joint_names)} joints in {self.yml_path}"
            )
        self._active_to_cspace_idx = []
        for joint_name in self.active_joints_name:
            if joint_name not in self.cspace_joint_names:
                raise ValueError(
                    f"Active joint {joint_name} not found in curobo cspace joints {self.cspace_joint_names}"
                )
            self._active_to_cspace_idx.append(self.cspace_joint_names.index(joint_name))

        self.device_cfg = DeviceCfg(device=compute_device) if compute_device is not None else DeviceCfg()

        self.use_cuda_graph = True

        self.use_graph_planner = False

        self.motion_planner = MotionPlanner(self._build_motion_planner_cfg(1))
        self.motion_planner.warmup(enable_graph=self.use_graph_planner, num_warmup_iterations=5)

        planner_joint_names = list(self.motion_planner.joint_names)
        if planner_joint_names != self.cspace_joint_names:
            new_retract = np.zeros(len(planner_joint_names), dtype=np.float32)
            for i, name in enumerate(planner_joint_names):
                if name in self.cspace_joint_names:
                    new_retract[i] = self.cspace_retract_config[self.cspace_joint_names.index(name)]
            self.cspace_joint_names = planner_joint_names
            self.cspace_retract_config = new_retract
            self._active_to_cspace_idx = [planner_joint_names.index(n) for n in self.active_joints_name]

        self.tool_frames = list(self.motion_planner.tool_frames)
        if not self.tool_frames:
            raise ValueError("No tool_frames found in curobo robot configuration.")

        self.ee_link = self.tool_frames[0]
        self.ik_solver = InverseKinematics(self._build_ik_cfg())
        self._default_tool_pose_criteria = {f: ToolPoseCriteria(device_cfg=self.device_cfg) for f in self.tool_frames}


        if self.use_cuda_graph:
            self._prewarm_single_modes()


    def _prewarm_single_modes(self):
        # Do not suppress CUDA faults: a ready marker must imply a healthy context.
        state = self.motion_planner.default_joint_state.clone().unsqueeze(0)
        current = JointState.from_position(
            state.position, joint_names=list(self.motion_planner.joint_names))
        goal = current.clone()
        goal.position[..., 0] += 0.05
        self.motion_planner.plan_cspace(
            goal_state=goal, current_state=current, max_attempts=1)
        torch.cuda.synchronize()
        state = self.ik_solver.default_joint_state.clone().unsqueeze(0)
        current = JointState.from_position(
            state.position, joint_names=list(self.ik_solver.joint_names))
        kin = self.ik_solver.compute_kinematics(current)
        goal = GoalToolPose.from_poses(
            kin.tool_poses.to_dict(), ordered_tool_frames=list(self.ik_solver.tool_frames),
            num_goalset=1)
        self.ik_solver.solve_pose(goal_tool_poses=goal, current_state=current, return_seeds=1)
        torch.cuda.synchronize()

    def plan_batch(self, *args, **kwargs):
        raise RuntimeError('This task-local adapter supports single-target planning only')
