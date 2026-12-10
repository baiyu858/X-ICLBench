"""Opt-in RobotManager subclass. No global registry or X5 file is modified."""
from types import SimpleNamespace
import numpy as np
from omegaconf import OmegaConf

from env.robot_manager.robot_manager import RobotManager
from handson.sim.isaaclab import bimanual_assembly_scene as official
from .contract import source_contract


EMBODIMENTS = {"rokae_wuji1_left": "left", "rokae_wuji1_right": "right"}


class ROKAEWuji1:
    def __init__(self, cfg):
        self.robot_name = cfg["robot_name"]
        self.side = EMBODIMENTS[self.robot_name]
        c = source_contract(self.side)
        self.robot_type = "arm"
        self.is_coupled = False
        self.default_root_pos = list(cfg["default_root_pos"])
        self.default_root_rot = list(cfg["default_root_rot"])
        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.arm_joints_name = c["arm_names"]
        self.gripper_joints_name = c["hand_names"]
        self.save_gripper_joints_name = c["canonical_names"]
        self.base_link = c["root_body"]
        self.ee_joint_name = c["arm_names"][-1]
        self.ee_link_name = c["palm_body"]
        self.ee_type = "hand"
        self.delta_matrix = np.eye(3)
        self.inv_delta_matrix = np.eye(3)
        self.global_trans_matrix = np.eye(3)
        self.camera = None
        self.static_camera_list = None
        self.SceneCfg = None
        # No placeholder cuRobo model: this stage must not construct a planner.
        self.curobo_yml_path = None


class ROKAEWujiRobotManager(RobotManager):
    """Register the new embodiment only inside this explicitly selected manager."""
    def _get_robot(self, cfg, idx):
        name = cfg.get("robot_name")
        if name not in EMBODIMENTS:
            return super()._get_robot(cfg, idx)
        if cfg.get("need_planner", True):
            raise ValueError("Stage 1 requires need_planner=false")
        return self._attach_scene_cfg(name, ROKAEWuji1(cfg), idx, cfg)

    def _get_robot_cfg(self, robot_name=None):
        if robot_name in EMBODIMENTS:
            return official._robot_cfg(EMBODIMENTS[robot_name], physics_backend="physx", hand_type="wuji1")
        return super()._get_robot_cfg(robot_name)

    def _setup_planner(self, robot):
        raise RuntimeError("Motion planning is intentionally outside stage 1")

    def _setup_robot_key(self):
        super()._setup_robot_key()
        for robot, articulation in zip(self.robot_list, self.robot_key):
            if robot.robot_name not in EMBODIMENTS:
                continue
            c = source_contract(robot.side)
            robot.arm_joint_indices, robot.arm_joints_name = articulation.find_joints(c["arm_names"], preserve_order=True)
            robot.gripper_joint_indices, robot.gripper_joints_name = articulation.find_joints(c["hand_names"], preserve_order=True)
            if robot.arm_joints_name != c["arm_names"] or robot.gripper_joints_name != c["hand_names"]:
                raise RuntimeError("Canonical RobotManager joint mapping failed")
            robot.action_dim = 7


def build_manager(dt=0.004, device="cpu"):
    robots = []
    for side in ("left", "right"):
        native = official._robot_cfg(side, physics_backend="physx", hand_type="wuji1")
        robots.append({"robot_type": "arm", "robot_name": f"rokae_wuji1_{side}",
                       "coupled": False, "need_planner": False,
                       "default_root_pos": list(native.init_state.pos),
                       "default_root_rot": list(native.init_state.rot)})
    cfg = OmegaConf.create({"robots": robots})
    manager = ROKAEWujiRobotManager(num_envs=1, env_spacing=4, config=cfg, dt=dt, device=device)
    return manager, cfg


def bind_manager(manager, scene, sim):
    manager.initialize(SimpleNamespace(scene=scene, sim=sim))
    manager._setup_robot_key()
    manager.set_robot_init_pose()
    manager.set_robot_init_state()
