"""Frozen shared Hard contract and strict publication gates for ICL038."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from collection_pipeline.resource_paths import repository_root
from collection_pipeline.module_registry import source_files
from core.common.camera_profile import DEFAULT_CAMERA_PROFILE
from core.common.clutter_selection import episode_split
from core.common.distractor_assets import asset_allowed_in_split, file_sha256, load_distractor_catalog
from core.common.hard_lighting import build_hard_lighting_schedule, hard_lighting_assignment
from core.common.hard_quality import QualityLimits, assess_rendered_layout
from core.common.hard_scene import HardSceneConfig, POLICY_VERSION
from core.common.collection_guard import atomic_json
TASK_ROOT = Path(__file__).resolve().parents[1]
RUNTIME = _PublicPath(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime'))
TASK = TASK_ROOT.name
VERSION = 'icl038_shared_camera_mesh7_v16'
CATALOG = RUNTIME / 'assets/distractors/unified/catalog.json'
EXCLUDE_WORDS = ('eraser', 'whiteboard', 'blackboard', 'chalkboard', 'glasses', 'scissors', 'comb')
LIMITS = QualityLimits(min_count=7, max_count=7, min_table_coverage=0.1, min_occupied_grid_cells=6)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def source_hashes():
    paths = list((TASK_ROOT / 'collection_tools').glob('*.py')) + list((TASK_ROOT / 'hard').glob('*.py'))
    paths += list(source_files().values()) + list((TASK_ROOT / 'hard').glob('*.npz')) + list((TASK_ROOT / 'hard').glob('*.json'))
    paths.extend((TASK_ROOT / 'scene_assets.py', repository_root() / 'src/core/common/episode_usd.py'))
    return {str(p.relative_to(repository_root())): file_sha256(p) for p in sorted(paths)}

def config_for_slot(slot, catalog=None):
    split = episode_split(slot)
    catalog = catalog or load_distractor_catalog(CATALOG)
    ids = tuple((a['id'] for a in catalog['assets'] if asset_allowed_in_split(a, split) and (not any((w in a['id'].lower() for w in EXCLUDE_WORDS))) and (0.055 <= min(a['size_m'][:2])) and (max(a['size_m'][:2]) <= 0.34) and (a['size_m'][2] <= 0.08)))
    if len(ids) < LIMITS.max_count:
        raise ValueError('Approved split does not contain enough distinct Hard assets')
    return HardSceneConfig(catalog_path=catalog['path'], distractor_asset_ids=ids, clutter_split=split, distractor_count=(7, 7), distractor_scale=(1.0, 1.2), clearance_m=0.015, max_placement_attempts=2000)

def batch_plan(batch_seed):
    catalog = load_distractor_catalog(CATALOG)
    plan = dict(interface_version=VERSION, task=TASK, split='hard', scene_policy=POLICY_VERSION, catalog_sha256=catalog['sha256'], release_id=catalog['release_id'], source_sha256=source_hashes(), lighting_schedule=build_hard_lighting_schedule(batch_seed), asset_partitions={s: asdict(config_for_slot(i, catalog)) for (s, i) in [('train', 0), ('eval', 50)]}, quality_limits=asdict(LIMITS), family_limit_per_scene=2, minimum_families=5, task_head_focal_mm=DEFAULT_CAMERA_PROFILE.focal_length_mm, task_view_margin=0.005, clutter_distribution_rationale='shared head camera; clutter >=6 cells and complete task+clutter >=9 cells', layout_policy='seeded_task_poses', maximum_episode_s=40.0, clutter_physics='static_visual; planner_obstacles_and_measured_clearance_required', approval='candidate_until_render_and_full_physical_episode_pass')
    plan['plan_sha256'] = digest(plan)
    return plan

def ensure_batch_plan(output, batch_seed):
    expected = _public_loads(json.dumps(batch_plan(batch_seed)))
    path = Path(output) / 'hard_batch_plan.json'
    if path.exists() and _public_loads(path.read_text()) != expected:
        raise ValueError('Hard inputs changed; use the original source/catalog or a new output directory')
    if not path.exists():
        atomic_json(path, expected)
    return expected

def require_family_diversity(items):
    families = Counter((i['asset'].get('family', i['asset']['id']) for i in items))
    if len(families) < 5 or max(families.values(), default=0) > 2:
        raise ValueError('Hard scene needs at least five families and at most two assets per family')

def validate_episode(directory, result, slot, batch_seed, *, verify_data=True):
    """No partial preview, missing quality evidence or Clean result is admitted."""
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.collection_checks import require_admissible
    from tasks.ICL038_retrieve_use_return_tool.collection_tools.cabinet_profile import require_current_pilot
    directory = Path(directory)
    require_admissible(result, directory)
    require_current_pilot(result)
    if result.get('dataset_split') != 'hard' or result.get('hard_episode_index') != slot or result.get('hard_batch_seed') != batch_seed:
        raise ValueError('Missing or wrong fixed Hard slot/batch/split')
    head = result.get('camera_contract', {}).get(DEFAULT_CAMERA_PROFILE.camera_name, {})
    if head.get('focal_length_mm') != DEFAULT_CAMERA_PROFILE.focal_length_mm:
        raise ValueError('ICL038 Hard requires the shared head camera focal length')
    if result.get('hard_source_sha256') != source_hashes():
        raise ValueError('Hard adapter/shared runtime source changed')
    for (name, expected) in result.get('hard_evidence_sha256', {}).items():
        path = (directory / name).resolve()
        if directory.resolve() not in path.parents or file_sha256(path) != expected:
            raise ValueError('Hard evidence hash changed: ' + name)
    required = {'hard_scene.json', 'hard_render_quality.json', 'hard_initial_rgb.png', 'hard_initial_masks.npz', 'hard_asset_fidelity.json', 'hard_scene_overrides.usda', 'distractor_catalog.json'}
    if not required <= result.get('hard_evidence_sha256', {}).keys():
        raise ValueError('Incomplete Hard evidence files')
    scene = _public_loads((directory / 'hard_scene.json').read_text())
    if scene != result.get('hard_scene') or scene.get('status') != 'applied':
        raise ValueError('Missing/mismatched applied Hard scene')
    if scene.get('policy_version') != POLICY_VERSION or scene.get('lighting_generalization') != hard_lighting_assignment(slot, batch_seed) or scene.get('catalog', {}).get('sha256') != file_sha256(CATALOG) or (scene.get('config') != _public_loads(json.dumps(asdict(config_for_slot(slot))))):
        raise ValueError('Hard scene differs from current shared policy/catalog/split')
    require_family_diversity(scene['distractors'])
    quality = _public_loads((directory / 'hard_render_quality.json').read_text())
    if quality['measurement'].get('task_and_clutter_occupied_grid_cells', 0) < 9 or not assess_rendered_layout(quality['measurement'], limits=LIMITS)['passed']:
        raise ValueError('Hard render/support/density/clearance gate failed')
    fidelity = _public_loads((directory / 'hard_asset_fidelity.json').read_text())
    if not fidelity.get('passed') or len(fidelity.get('assets', [])) != len(scene['distractors']):
        raise ValueError('Missing Hard asset fidelity evidence')
    guard = result.get('hard_runtime_validation', {})
    if guard.get('status') != 'passed' or guard.get('method') != 'authored_USD_local_geometry_at_PhysX_measured_actor_pose_v2' or guard.get('checked_physics_steps', 0) < result['physics_steps'] or (result.get('hard_planning_obstacle_count') != len(scene['distractors'])):
        raise ValueError('Hard clutter not checked throughout the physical episode/planner')
    if verify_data:
        from core.common.five_camera_dataset import validate_dataset
        validate_dataset(directory, result, result['camera_videos']['cam_head']['frames'], result['physics_steps'])
    return scene
