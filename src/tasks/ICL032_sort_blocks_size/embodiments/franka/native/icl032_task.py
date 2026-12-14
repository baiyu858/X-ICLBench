"""Native scene lifecycle; measured sorting acceptance is evaluated by the runner."""
from task.RoboDojo.tasks.stack_blocks import StackBlocksCommon
from env.environment.task_env import TaskEnv
class SortBlocksSize(StackBlocksCommon, TaskEnv):
    def gen_instruction(self, env_idx):
        return ['Arrange the five blocks in a row from largest to smallest, left to right.']
    def run_reward(self):
        pass
