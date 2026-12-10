"""Sample Hard appearance and include its obstacles in planning and monitoring."""
from pathlib import Path

from collection_pipeline.resource_paths import expand_path

ROOT = Path(__file__).resolve().parents[1]


def apply(episode):
    from core.common.clutter_selection import clutter_config_for_episode
    from core.common.hard_scene import apply_hard_scene
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    from core.common.task_hard import RuntimeGuard, rendered_bounds, scene_placement

    args = episode.args
    placement, _, objects = scene_placement(episode.native_env)
    config = clutter_config_for_episode(
        ROOT / 'assets/seeded_hard_clutter_pool.json', args.hard_episode_index,
        catalog_path=expand_path('${ROBODOJO_CLUTTER_CATALOG}'))
    plan = apply_hard_scene(
        episode.native_env, args.output_dir, args.seed,
        episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed,
        config=config, **placement)
    episode.hard_clutter_paths = {}
    for obstacle in plan['distractors']:
        path = obstacle['prim_path']
        obstacle['actual_bounds_world_m'] = [v.tolist() for v in rendered_bounds(episode.stage, path)]
        episode.hard_clutter_paths[obstacle['asset']['id']] = path
    episode.seeded_hard_guard = RuntimeGuard(episode, objects, plan, DEFAULT_SCENE_PROFILE.camera)
    episode.seeded_hard_guard.check(check_view=True)
    episode.result.update(hard_scene=plan, hard_runtime_validation=episode.seeded_hard_guard.report)
