"""Native TaskEnv lifecycle without X5-specific configuration overrides."""
from task.RoboDojo.tasks.align_blocks import AlignBlocksCommon
from env.environment.task_env import TaskEnv

class PickPlaceBlock(AlignBlocksCommon, TaskEnv):
    def gen_instruction(self, env_idx):
        return ['Pick up the red block and place it in the green plate.']

    def run_reward(self):
        rm=self.reward_manager
        rm.check([rm.is_A_in_B(label_A='target',label_B='green_plate')])
