from task.RoboDojo.tasks.sort_nesting_dolls_by_size import SortNestingDollsBySizeCommon
from env.environment.task_env import TaskEnv
class BeatBlockHammer(SortNestingDollsBySizeCommon, TaskEnv):
    def gen_instruction(self, env_idx):
        return ['Pick up the hammer by its handle and strike the green target with the working face.']
    def run_reward(self):
        return None
