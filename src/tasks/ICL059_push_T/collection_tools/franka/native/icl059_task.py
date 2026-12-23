from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
class PickPlaceBlock(TaskEnv):
    def __init__(self,*a,**k):
        self.reward_manager=RewardManager(1)
        super().__init__(*a,**k)
    def _post_setup_scene(self,sim):
        super()._post_setup_scene(sim);self.reward_manager.initialize(self)
    def run_reward(self):pass
    def gen_instruction(self,env_idx):return ['Push the T block to match the target.']
