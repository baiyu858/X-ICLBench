"""RoboDojo TaskEnv entry point for the first Ego2Sim twin example.

This module intentionally follows RoboDojo's native task shape.  The matching
scene file is ``config/pick_place_object_twin.yml`` and the runtime task name is
the module/class basename: ``pick_place_object_twin``.

Saved evaluation layouts must assign the selected object the ``target`` label
and every other manipulable object a unique ``distractor_``-prefixed label.
This keeps the task code independent of which object is selected in an episode.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager
from .pick_place_t12_scene import bind_scene_lifecycle, configure_task

class PickPlaceObjectTwinCommon:
    """Task behavior shared by RoboDojo runtime wrappers."""

    def __init__(self, config, app, **kwargs):
        super().__init__(configure_task(config), app, **kwargs)
        bind_scene_lifecycle(self)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 1200

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def run_reward(self):
        """Check target placement, distractor exclusion and open grippers.

        run_p00_oracle additionally verifies radial placement, velocities,
        physical lift/transport and return to the initial arm configuration.
        """
        rm = self.reward_manager
        distractor_labels = rm.func_parser.get_label_by_prefix('distractor_')
        rm.check([rm.is_A_in_B(label_A='target', label_B='green_plate'), rm.is_not_any_A_in_B(label_A=distractor_labels, label_B='green_plate'), rm.is_all_gripper_open(open_threshold=0.8)])

    def gen_instruction(self, env_idx):
        """Return a template resolved from the episode's ``target`` label."""
        return ['Pick up the red block and place it in the green plate.']

class pick_place_object_twin(PickPlaceObjectTwinCommon, TaskEnv):
    """Runtime class discovered by RoboDojo's task registry."""
    pass
