"""Native lifecycle and ordered stack reward, using source block models."""
from task.RoboDojo.tasks.stack_blocks import StackBlocksCommon
from env.environment.task_env import TaskEnv
class StackBlocksThree(StackBlocksCommon, TaskEnv):
    def gen_instruction(self, env_idx):
        order=getattr(self,'stack_order',['block_0','block_1','block_2'])
        return [f'Stack {order[1]} on {order[0]}, then {order[2]} on {order[1]}.']
    def run_reward(self):
        rm=self.reward_manager
        rm.check([rm.is_stacked(label_list=self.stack_order,xy_threshold=.02,in_order=True),rm.all_robot_back_to_origin()])
