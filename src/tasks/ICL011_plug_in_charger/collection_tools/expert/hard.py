"""T11 placement, accepted slots and provenance for the shared Hard scene API."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import os
import json
from pathlib import Path
import numpy as np
from core.common.distractor_assets import load_distractor_catalog, file_sha256
from core.common.hard_lighting import HARD_BATCH_SIZE, build_hard_lighting_schedule, hard_lighting_assignment
from core.common.hard_scene import HardSceneConfig, POLICY_VERSION
from core.common.clutter_selection import TASK_POOLS, clutter_config_for_episode
from tasks.ICL011_plug_in_charger.collection_tools.expert.appearance import TASK_COLOR_FACTOR
from tasks.ICL011_plug_in_charger.collection_tools.expert.layout_randomization import POLICY as LAYOUT_POLICY
from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import POLICY as MOTION_POLICY
ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path(os.environ.get('T11_MATERIAL_CATALOG', str(ROOT / 'assets/hard/distractors/catalog.json')))
SHARED_POOL = Path(os.environ.get('T11_MATERIAL_POOL', str(TASK_POOLS / 'ICL011_plug_in_charger.json')))
from core.common.task_hard import PLACEMENT_POLICY as PLACEMENT_VERSION
WORKSPACE_MAX_Y = 0.1
WORKSPACE_MIN_Y = -0.34
WORKSPACE_HALF_WIDTH = 0.32
HARD_FILES = ('hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json')

def add_hard_arguments(parser, *, batch=False):
    parser.add_argument('--hard', action='store_true', help='Enable shared Hard train50/eval25 pools and adaptive 5..11 distractors')
    if not batch:
        parser.add_argument('--hard-smoke-seconds', type=float, default=0.0)
    parser.add_argument('--hard-batch-seed', type=int, default=0, help='Fixed seed for the 75 accepted lighting slots; preserve when resuming')
    if not batch:
        parser.add_argument('--hard-episode-index', type=int, help='Hard accepted-data slot 0..74; retries keep the same slot')

def hard_config(episode_index=0):
    if os.environ.get('T11_REPAIRED_LAYOUT'):
        from tasks.ICL011_plug_in_charger.collection_tools.layout_review.frozen_repair import config
        return config(episode_index)
    if os.environ.get('T11_MATERIAL_CATALOG') or os.environ.get('T11_MATERIAL_POOL'):
        if not (os.environ.get('T11_MATERIAL_CATALOG') and os.environ.get('T11_MATERIAL_POOL')):
            raise ValueError('Select both T11 material catalog and its matching frozen pool')
        config = clutter_config_for_episode(SHARED_POOL, episode_index, catalog_path=CATALOG, max_placement_attempts=2000)
        config = replace(config, distractor_count=(5, 11))
    else:
        from core.common.task_hard import config_for_task
        config = config_for_task('ICL011_plug_in_charger', episode_index)
    return replace(config, catalog_path=str(Path(config.catalog_path).resolve(strict=True)))

def canonical_config(config):
    """Compare catalog identity consistently across symlinked workspace paths."""
    config = _public_loads(json.dumps(config))
    config['catalog_path'] = str(Path(config['catalog_path']).resolve(strict=True))
    return config

def sample_scene(seed, *, layout, **kwargs):
    if os.environ.get('T11_REPAIRED_LAYOUT'):
        from tasks.ICL011_plug_in_charger.collection_tools.layout_review.frozen_repair import sample
        return sample(seed, layout=layout, **kwargs)
    from core.common.task_hard import sample_scene as shared_sample
    targets = []
    for group in layout['Rigid'].values():
        for item in group:
            p = np.asarray(item['default_pos'], float)
            half = np.array([0.035, 0.05, 0.025]) if item.get('label', item.get('category')) == 'charger' else np.array([0.09, 0.035, 0.025])
            targets.append((p - half, p + half))
    return shared_sample(seed, task_bounds=targets, **kwargs)

def batch_plan(batch_seed):
    if os.environ.get('T11_REPAIRED_LAYOUT'):
        from tasks.ICL011_plug_in_charger.collection_tools.layout_review.frozen_repair import context
        from core.common.task_hard import digest
        (directory, quality, scene) = context()
        if batch_seed != scene['lighting_generalization']['batch_seed']:
            raise ValueError('T11 repaired layout lighting seed differs from its reviewed batch')
        plan = dict(task='ICL011_plug_in_charger', batch_seed=batch_seed, repair_directory=str(directory), source_slot=quality['source_slot'], nas_episode_index=quality['nas_episode_index'], catalog_sha256=quality['catalog_sha256'], source_layout_sha256=quality['source_layout_sha256'], repair_scene_sha256=file_sha256(directory / 'hard_scene.json'), quality_sha256=file_sha256(directory / 'quality.json'), task_appearance_identity=quality['task_appearance_identity'], placement_policy=scene['placement_policy'], motion_validation_policy=MOTION_POLICY)
        plan['plan_sha256'] = digest(plan)
        return plan
    from core.common.task_hard import batch_plan as shared_plan, digest
    plan = shared_plan('ICL011_plug_in_charger', batch_seed)
    if os.environ.get('T11_MATERIAL_CATALOG') or os.environ.get('T11_MATERIAL_POOL'):
        plan['clutter_pool'] = _public_loads(SHARED_POOL.read_text())
        plan['asset_partitions'] = [dict(slots=[0, 49], config=asdict(hard_config(0))), dict(slots=[50, 74], config=asdict(hard_config(50)))]
    for partition in plan['asset_partitions']:
        partition['config'] = canonical_config(partition['config'])
    plan.update(motion_validation_policy=MOTION_POLICY, task_color_factor=TASK_COLOR_FACTOR, task_layout_policy=LAYOUT_POLICY)
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = digest(plan)
    return _public_loads(json.dumps(plan))

def ensure_batch_plan(directory, batch_seed):
    expected = batch_plan(batch_seed)
    path = Path(directory) / 'hard_batch_plan.json'
    if path.exists():
        if _public_loads(path.read_text()) != expected:
            raise ValueError('hard_batch_plan.json differs: preserve the batch seed, catalog and Hard policies')
    else:
        with path.open('x') as stream:
            json.dump(expected, stream, indent=2)
            stream.write('\n')
    return expected

def protected_regions(bounds, layout):
    """RoboDojo-style outer bands around a protected task zone and robot mounts."""
    protected = [[-0.34, bounds[1], 0.34, 0.08], [-0.38, -0.55, -0.22, -0.36], [0.22, -0.55, 0.38, -0.36]]
    for group in layout['Rigid'].values():
        for item in group:
            (x, y) = item['default_pos'][:2]
            half = (0.06, 0.07) if item.get('label', item.get('category')) == 'charger' else (0.11, 0.06)
            protected.append([x - half[0], y - half[1], x + half[0], y + half[1]])
    return protected

def placement(env, layout):
    """Read the real table and protect mounts and measured initial task bounds.

    These placement exclusions are not a swept-motion certificate. Each physics
    step separately verifies measured robot/object meshes against visual clutter.
    """
    from core.common.hard_scene_usd import world_bounds
    table = env.scene_manager._tables[0]
    (low, high) = world_bounds(env.scene_manager.stage, table.prim_path)
    if low[1] >= WORKSPACE_MAX_Y or high[1] <= WORKSPACE_MAX_Y:
        raise ValueError('Native T11 table does not contain the declared front/rear workspace split')
    bounds = [*low[:2].tolist(), *high[:2].tolist()]
    regions = protected_regions(bounds, layout)
    for obj in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values():
        if obj.instance_config.get('label') in ('charger', 'socket'):
            (object_low, object_high) = world_bounds(env.scene_manager.stage, obj.prim_path)
            regions.append([*object_low[:2].tolist(), *object_high[:2].tolist()])
    return dict(table_bounds_xy=bounds, tabletop_z=float(high[2]), protected_regions=regions)

def head_rectangle(low, high):
    from core.common.task_hard import head_rectangle as project
    return project(low, high).tolist()

def check_head_view(plan, layout, stage=None, task_paths=None):
    from core.common.task_hard import head_rectangle as project, item_bounds, require_in_frame, overlap_fraction
    targets = []
    for group in layout['Rigid'].values():
        for item in group:
            p = np.asarray(item['default_pos'], float)
            half = np.array([0.035, 0.05, 0.025]) if item.get('label', item.get('category')) == 'charger' else np.array([0.09, 0.035, 0.025])
            if stage is not None and task_paths and (item.get('label') in task_paths):
                from core.common.hard_scene_usd import exact_visible_bounds
                rect = project(*exact_visible_bounds(stage, task_paths[item['label']]))
            else:
                rect = project(p - half, p + half)
            require_in_frame(rect, item.get('label', 'task'))
            targets.append(rect)
    records = []
    for item in plan['distractors']:
        if stage is not None and item['asset'].get('exact_support_geometry'):
            from core.common.hard_scene_usd import exact_visible_bounds
            rect = project(*exact_visible_bounds(stage, item['prim_path']))
        else:
            rect = project(*item_bounds(item))
        require_in_frame(rect, item['asset']['id'])
        if any((overlap_fraction(rect, target) > 0.12 for target in targets)):
            raise ValueError('Hard distractor occludes task: ' + item['asset']['id'])
        records.append(dict(id=item['asset']['id'], normalized_image_bounds=rect.tolist()))
    return dict(status='passed', camera='shared_official_head', method='complete_projected_AABBs', image_margin=0.02, placement_policy=PLACEMENT_VERSION, distractors=records)

def apply_scene(env, layout, args, visuals):
    from core.common.hard_scene import apply_hard_scene, _hard_visual_metadata
    config = hard_config(args.hard_episode_index)
    frozen = args.output_dir.parent / 'hard_batch_plan.json'
    if frozen.exists() and _public_loads(frozen.read_text()) != batch_plan(args.hard_batch_seed):
        raise ValueError('Hard assets or policies changed after the batch was frozen')
    plan = apply_hard_scene(env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, config=config, scene_sampler=lambda seed, **kw: sample_scene(seed, layout=layout, **kw), **placement(env, layout))
    from core.common.task_hard import require_in_frame, head_rectangle as project
    from core.common.hard_scene_usd import world_bounds, exact_visible_bounds
    for item in plan['distractors']:
        bounds_fn = exact_visible_bounds if item['asset'].get('exact_support_geometry') else world_bounds
        require_in_frame(project(*bounds_fn(env.scene_manager.stage, item['prim_path'])), item['asset']['id'])
    task_paths = {o.instance_config.get('label'): o.prim_path for o in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()}
    plan['head_view_validation'] = check_head_view(plan, layout, env.scene_manager.stage, task_paths)
    if os.environ.get('T11_REPAIRED_LAYOUT'):
        plan['head_view_validation']['placement_policy'] = plan['placement_policy']
    else:
        plan['placement_policy'] = PLACEMENT_VERSION
    from pxr import Usd
    from tasks.ICL011_plug_in_charger.collection_tools.expert.appearance import darken_task_materials
    (stage, layer) = env._shared_hard_layer
    with Usd.EditContext(stage, layer):
        plan['task_appearance'] = darken_task_materials(env)
    layer.Export(str(args.output_dir / 'hard_scene_overrides.usda'))
    plan['overrides_sha256'] = file_sha256(args.output_dir / 'hard_scene_overrides.usda')
    (args.output_dir / 'hard_scene.json').write_text(json.dumps(plan, indent=2) + '\n')
    return _hard_visual_metadata(visuals, plan)

class MotionClearance:
    """Validate actual visible meshes at measured physics steps.

    Bounds and the 3 mm margin are diagnostic broad-phase checks only. Neither
    an overlapping bound nor an invented pose between samples rejects an episode.
    This is sampled validation, not a continuous-motion collision certificate.
    """

    def __init__(self, episode, plan):
        from core.common.native_x5 import robot_root
        from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import visual_mesh, POLICY
        self.stage = episode.world.stage
        output = getattr(getattr(episode, 'args', None), 'output_dir', None)
        self.output_dir = Path(output) if output is not None else None
        self.paths = [obj.prim_path for obj in episode.native_objects.values()]
        for key in episode.manager.robot_key:
            root = robot_root(key, self.stage)
            self.paths.extend((root + '/' + link for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera') if self.stage.GetPrimAtPath(root + '/' + link)))
        self.meshes = {path: visual_mesh(self.stage, path, excluded_roots=self.paths)[0] for path in self.paths}
        self.object_paths = {name: obj.prim_path for (name, obj) in episode.native_objects.items()}
        self.obstacles = [(item['asset']['id'], *visual_mesh(self.stage, item['prim_path'])) for item in plan['distractors']]
        self.report = dict(status='pending', checked_physics_steps=0, method=POLICY, clearance_m=0.0, proximity_margin_m=0.003, placement_policy=PLACEMENT_VERSION, broad_phase_candidates=0, broad_phase_only_overlaps=0, proximity_candidates=0, interpolated_poses_used_for_rejection=False, continuous_collision_certified=False, open_mesh_components=sum((mesh.open_components for mesh in self.meshes.values())) + sum((mesh.open_components for (_, mesh, _) in self.obstacles)))
        self.publish_progress()

    def publish_progress(self):
        """Persist live validation counters without changing collision decisions."""
        if self.output_dir is None:
            return
        try:
            target = self.output_dir / 'hard_motion_clearance_live.json'
            temporary = target.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.report, indent=2) + '\n')
            temporary.replace(target)
        except OSError as exc:
            self.report['progress_write_error'] = str(exc)

    def planned_intersection(self, carried_name, position, rotation, obstacle_index):
        """Use the same mesh geometry for a planned held-object pose.

        This is a planning candidate check and never alters measured evidence.
        """
        from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import mesh_intersection
        matrix = np.eye(4)
        matrix[:3, :3] = np.asarray(rotation).T
        matrix[3, :3] = position
        (_, obstacle, other_matrix) = self.obstacles[obstacle_index]
        return mesh_intersection(self.meshes[self.object_paths[carried_name]], matrix, obstacle, other_matrix)

    def check(self):
        from pxr import UsdGeom
        from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import mesh_intersection, rigid_matrix, world_bounds
        cache = UsdGeom.XformCache()
        for (path, mesh) in self.meshes.items():
            matrix = rigid_matrix(self.stage, path, cache)
            bounds = world_bounds(mesh, matrix)
            for (name, obstacle, other_matrix) in self.obstacles:
                other_bounds = world_bounds(obstacle, other_matrix)
                gaps = np.maximum(bounds[0] - other_bounds[1], other_bounds[0] - bounds[1])
                if np.any(gaps > 0.003):
                    continue
                self.report['proximity_candidates'] += 1
                if np.any(gaps > 0.0):
                    continue
                self.report['broad_phase_candidates'] += 1
                evidence = mesh_intersection(mesh, matrix, obstacle, other_matrix)
                if evidence:
                    self.report.update(status='failed', object=path, distractor=name, evidence=evidence, measured_check_index=self.report['checked_physics_steps'])
                    if self.output_dir is not None:
                        try:
                            filename = 'hard_mesh_intersection.npz'
                            np.savez_compressed(self.output_dir / filename, object_vertices=np.asarray(mesh.mesh.vertices), object_faces=np.asarray(mesh.mesh.faces), object_matrix=matrix, distractor_vertices=np.asarray(obstacle.mesh.vertices), distractor_faces=np.asarray(obstacle.mesh.faces), distractor_matrix=other_matrix)
                            self.report['evidence_file'] = filename
                        except OSError as exc:
                            self.report['evidence_write_error'] = str(exc)
                    self.publish_progress()
                    raise RuntimeError(f'Hard visual clutter mesh intersection at measured pose: {path} / {name} ({evidence})')
                self.report['broad_phase_only_overlaps'] += 1
        self.report['checked_physics_steps'] += 1
        self.report['status'] = 'passed'
        if self.report['checked_physics_steps'] % 250 == 0:
            self.publish_progress()
        if self.output_dir is not None and self.report['checked_physics_steps'] % 1000 == 0:
            print('[T11 MESH CLEARANCE] ' + json.dumps(self.report), flush=True)

def validate_episode(directory, result, *, episode_index=None, batch_seed=None):
    """Verify applied scene and frozen slot separately from physical success."""
    directory = Path(directory)
    plan = _public_loads((directory / 'hard_scene.json').read_text())
    expected_placement = PLACEMENT_VERSION
    if os.environ.get('T11_REPAIRED_LAYOUT'):
        from tasks.ICL011_plug_in_charger.collection_tools.layout_review.frozen_repair import context
        expected_placement = context()[2]['placement_policy']
    assignment = plan['lighting_generalization']
    index = assignment['episode_index'] if episode_index is None else episode_index
    seed = assignment['batch_seed'] if batch_seed is None else batch_seed
    if result.get('dataset_split') != 'hard' or plan['status'] != 'applied' or plan['policy_version'] != POLICY_VERSION or (plan.get('placement_policy') != expected_placement) or (plan.get('head_view_validation', {}).get('status') != 'passed') or (plan.get('task_appearance', {}).get('factor') != TASK_COLOR_FACTOR) or (canonical_config(plan['config']) != canonical_config(asdict(hard_config(index)))) or (assignment != hard_lighting_assignment(index, seed)) or (result.get('hard_episode_index') != index) or (result.get('hard_batch_seed') != seed) or (_public_loads(json.dumps(result.get('hard_scene'))) != plan) or (result.get('capture_profile') != 't11_five_camera_rgbd_v1') or (result.get('recording_complete') is not True) or (result.get('timeline_validation', {}).get('status') != 'native_step_alignment_verified') or (result.get('hard_runtime_validation', {}).get('status') != 'passed') or (result.get('hard_runtime_validation', {}).get('checked_view_frames', 0) < result.get('video_frames', 1)) or (result.get('hard_motion_clearance', {}).get('status') != 'passed') or (result.get('hard_motion_clearance', {}).get('method') != MOTION_POLICY) or (result.get('hard_motion_clearance', {}).get('checked_physics_steps', 0) < 1):
        raise ValueError('Hard episode metadata, slot, motion guard or capture validation differs')
    if file_sha256(directory / 'hard_scene_overrides.usda') != plan['overrides_sha256']:
        raise ValueError('Hard USD override hash mismatch')
    if file_sha256(directory / 'distractor_catalog.json') != plan['catalog']['sha256']:
        raise ValueError('Hard distractor catalog snapshot hash mismatch')
    if plan['catalog']['sha256'] != file_sha256(hard_config(index).catalog_path):
        raise ValueError('Hard episode used a different T11 distractor catalog')
    table = plan['applied_table']
    texture = plan['table'].get('texture_file')
    if texture and file_sha256(directory / texture) != table['texture_sha256']:
        raise ValueError('Hard table texture hash mismatch')
    return plan

def accepted_slots(attempts):
    slots = [a['hard_episode_index'] for a in attempts if a.get('accepted')]
    if len(slots) != len(set(slots)):
        raise ValueError('More than one accepted episode for a Hard slot')
    if any((type(i) is not int or not 0 <= i < HARD_BATCH_SIZE for i in slots)):
        raise ValueError('Invalid accepted Hard slot')
    return set(slots)

def quota_summary(attempts, batch_seed):
    slots = accepted_slots(attempts)
    counts = Counter((hard_lighting_assignment(i, batch_seed)['color_name'] for i in slots))
    complete = slots == set(range(HARD_BATCH_SIZE))
    expected = dict(native=37, red=13, green=13, blue=12)
    if complete and dict(counts) != expected:
        raise ValueError('Hard lighting quota differs from the frozen batch')
    return dict(accepted_slots=len(slots), complete=complete, lighting_counts={k: counts[k] for k in expected}, expected_counts=expected)
