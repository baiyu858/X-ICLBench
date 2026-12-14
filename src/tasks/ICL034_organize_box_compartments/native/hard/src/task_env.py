"""RoboDojo TaskEnv for sorting and physically closing the toolbox."""
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager

from spec import CLOSED_DEG, INSTRUCTION, OPEN_DEG, TARGETS


class icl034_organize_box_compartments(TaskEnv):
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 60_000

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def gen_instruction(self, env_idx):
        return [INSTRUCTION]

    def run_reward(self):
        manager = self.reward_manager
        placement = [
            manager.is_pointA_in_B_functional_bbox(
                label_A=label, label_B="toolbox", B_functional_tag=f"{label}_slot")
            for label in TARGETS
        ]
        manager.check([
            *placement,
            manager.is_joint_position_above_ratio("toolbox", 1 - CLOSED_DEG / OPEN_DEG, tag="lid_joint"),
            manager.is_all_gripper_open(open_threshold=.8),
            manager.all_robot_back_to_origin(),
        ])
