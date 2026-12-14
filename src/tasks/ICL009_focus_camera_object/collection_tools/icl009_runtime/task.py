from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager


class ICL009ToyCameraTask(TaskEnv):
    """Native scene shell; measured task logic lives in the expert controller."""

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 1400

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def run_reward(self):
        return None

    def gen_instruction(self, env_idx):
        return ["Hold the child toy camera so its lens points at the target toy."]
