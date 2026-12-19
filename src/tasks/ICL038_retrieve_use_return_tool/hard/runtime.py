"""Shared scene application, actual head RGB/masks and measured clutter guards."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.collection_guard import atomic_json
from core.common.distractor_assets import file_sha256
from core.common.hard_quality import assess_rendered_layout, require_asset_quality
from core.common.hard_scene import apply_hard_scene, _hard_visual_metadata
from core.common.task_hard import rendered_bounds, sample_scene
from tasks.ICL038_retrieve_use_return_tool.collection_tools import run_expert as clean
from .interface import LIMITS, config_for_slot, require_family_diversity, source_hashes

def apply_scene(episode):
    (stage, args) = (episode.stage, episode.args)
    table_path = episode.result['official_visuals']['table_path']
    (low, high) = rendered_bounds(stage, table_path)
    task_bounds = [rendered_bounds(stage, episode.layout[key]) for key in ('cabinet_path', 'board_path')]
    protected = [[a[0] - 0.04, a[1] - 0.04, b[0] + 0.04, b[1] + 0.04] for (a, b) in task_bounds]
    (a, b) = task_bounds[0]
    protected.append([a[0] - 0.07, a[1] - episode.layout['drawer_open_target_m'] - 0.1, b[0] + 0.07, b[1] + 0.04])
    camera = episode.env._official_scene_profile.camera
    robot_bounds = []
    for arm in range(2):
        for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera'):
            path = f'/World/envs/env_0/robot{arm}/{link}'
            if not stage.GetPrimAtPath(path):
                continue
            try:
                robot_bounds.append(rendered_bounds(stage, path))
            except ValueError:
                continue
    if len(robot_bounds) < 10:
        raise ValueError('Initial robot geometry missing from clutter preflight')
    anchor = episode.layout['layout_variation']['recovery_anchor_slot']
    sweep_file = Path(__file__).with_name(f'recovery_sweep_anchor{anchor}.npz')
    sweep = np.load(sweep_file)['boxes']
    robot_bounds.extend(sweep)
    episode.result['hard_reference_sweep'] = {'boxes': len(sweep), 'sha256': file_sha256(sweep_file), 'margin_m': 0.025, 'source': f'accepted_target_hard_anchor{anchor}', 'guide_only': True}
    config = config_for_slot(args.hard_episode_index)

    def sampler(seed, **kwargs):
        from .packing import sample_density_scene
        return sample_density_scene(seed, task_bounds=task_bounds, camera=camera, **{**kwargs, 'config': config, 'robot_bounds': robot_bounds})
    plan = apply_hard_scene(episode.env, args.output_dir, args.seed, episode_index=args.hard_episode_index, batch_seed=args.hard_batch_seed, table_bounds_xy=[*low[:2], *high[:2]], tabletop_z=float(high[2]), protected_regions=protected, config=config, scene_sampler=sampler, preserve_failed_layer=True)
    episode.hard_plan = plan
    episode.result.update(dataset_split='hard', hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed, hard_scene=plan, hard_source_sha256=source_hashes())
    _hard_visual_metadata(episode.result['official_visuals'], plan)

class HardBackend(clean.ExpertBackend):

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        base = self.env.arms[index].kine.base
        for (n, item) in enumerate(self.env.hard_plan['distractors']):
            (low, high) = np.asarray(item['actual_bounds_world_m'])
            center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
            q = np.roll(Rotation.from_matrix(base[:3, :3].T).as_quat(), 1)
            model['cuboid'][f'hard_clutter_{n:03d}'] = dict(dims=np.maximum(high - low, 0.0001).tolist(), pose=[*center, *q])
        self.env.result['hard_planning_obstacle_count'] = len(self.env.hard_plan['distractors'])
        return model

class MeasuredGuard:
    """Conservative visible bounds at measured PhysX poses; no continuous proof."""

    def __init__(self, episode):
        from pxr import Usd, UsdGeom
        from isaacsim.core.prims import RigidPrim
        self.episode = episode
        self.obstacles = [(i['asset']['id'], np.asarray(i['actual_bounds_world_m'])) for i in episode.hard_plan['distractors']]
        self.bodies = []
        paths = {p: v for (p, v) in episode.body_views.items()}
        for arm in episode.arms:
            for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera'):
                path = arm.root_path + '/' + link
                if not episode.stage.GetPrimAtPath(path):
                    continue
                view = RigidPrim(prim_paths_expr=path, name='hard_guard_' + str(len(paths)), reset_xform_properties=False)
                view.initialize()
                paths[path] = view
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        transforms = UsdGeom.XformCache()
        from .body_geometry import authored_body_points
        frame_evidence = {}
        for (path, view) in paths.items():
            root = episode.stage.GetPrimAtPath(path)
            (points, evidence) = authored_body_points(root, cache, transforms)
            (position, quaternion) = view.get_world_poses()
            actual = clean.array(position)[0]
            evidence['initial_measured_position_m'] = actual.tolist()
            evidence['authored_to_measured_translation_m'] = float(np.linalg.norm(actual - np.asarray(evidence['authored_position_m'])))
            if path == episode.layout['eraser_path'] and points is not None:
                size = np.ptp(points, axis=0)
                center = (points.min(0) + points.max(0)) / 2
                if np.linalg.norm(center[:2]) > 0.01 or np.any(size > np.asarray(episode.size) + 0.02):
                    raise ValueError('Eraser body-local geometry frame inconsistent with source asset')
            frame_evidence[path] = evidence
            if points is not None:
                self.bodies.append((path, view, points))
        if len(self.bodies) < 10:
            raise ValueError('Missing native task/robot geometry for Hard guard')
        self.report = dict(status='pending', checked_physics_steps=0, method='authored_USD_local_geometry_at_PhysX_measured_actor_pose_v2', geometry_frame_evidence=frame_evidence, clutter_physics='static_visual_only', continuous_collision_certified=False)

    def check(self):
        try:
            for (path, view, local) in self.bodies:
                (p, q) = view.get_world_poses()
                r = Rotation.from_quat(np.roll(clean.array(q)[0], -1)).as_matrix()
                points = local @ r.T + clean.array(p)[0]
                (low, high) = (points.min(0), points.max(0))
                for (name, (a, b)) in self.obstacles:
                    if np.all(np.minimum(high, b) - np.maximum(low, a) > 0):
                        self.report['intersection'] = {'body': path, 'clutter': name, 'body_world_bounds': [low.tolist(), high.tolist()], 'clutter_world_bounds': [a.tolist(), b.tolist()]}
                        raise ValueError('Clutter intersects measured robot/task: ' + name + ' / ' + path)
            self.report.update(status='passed', checked_physics_steps=self.report['checked_physics_steps'] + 1)
        except Exception as exc:
            self.report.update(status='failed', error=str(exc))
            raise

def inspect_scene(episode):
    """Measure source fidelity, actual support and actual main-camera pixels."""
    from pxr import Usd
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics
    from PIL import Image
    from core.common.hard_scene_usd import exact_visible_bounds
    from core.common.material_fidelity import assert_material_fidelity
    out = episode.args.output_dir
    (records, contacts, boxes) = ([], [], [])
    for (n, item) in enumerate(episode.hard_plan['distractors']):
        asset = item['asset']
        require_asset_quality(asset['quality_certificate'], current_sha256=file_sha256(asset['resolved_path']))
        wrapper_path = out / f'asset_composition_{n:03d}.usda'
        wrapper = Usd.Stage.CreateNew(str(wrapper_path))
        prim = wrapper.DefinePrim('/Asset', 'Xform')
        wrapper.SetDefaultPrim(prim)
        prim.GetReferences().AddReference(asset['resolved_path'])
        wrapper.GetRootLayer().Save()
        fidelity = assert_material_fidelity(asset['resolved_path'], wrapper_path, source_modules=asset.get('runtime_shader_modules'), candidate_modules=asset.get('runtime_shader_modules'))
        episode.scene_assets.make_portable(wrapper_path.name)
        (low, high) = exact_visible_bounds(episode.stage, item['prim_path'])
        contacts.append(dict(asset_id=asset['id'], minimum_mesh_above_table_m=float(low[2] - episode.hard_plan['placement']['tabletop_z'])))
        bounds = episode.hard_plan['placement']['table_bounds_xy']
        if np.any(low[:2] < np.array(bounds[:2])) or np.any(high[:2] > np.array(bounds[2:])):
            raise ValueError('Hard object outside the actual table: ' + asset['id'])
        for (a, b) in boxes:
            if np.all(np.minimum(high, b) - np.maximum(low, a) > 0):
                raise ValueError('Intersecting Hard clutter geometry')
        boxes.append((low, high))
        label = f'icl038_clutter_{n:03d}'
        add_update_semantics(episode.stage.GetPrimAtPath(item['prim_path']), label, type_label='class')
        records.append(dict(id=asset['id'], asset_sha256=asset['sha256'], dependencies=asset.get('dependencies', {}), certificate=asset['quality_certificate'], material_fidelity=fidelity, label=label))
    atomic_json(out / 'hard_asset_fidelity.json', dict(passed=True, assets=records, approval_scope='released_static_visual_assets_only'))
    table_path = episode.result['official_visuals']['table_path']
    add_update_semantics(episode.stage.GetPrimAtPath(table_path), 'icl038_table', type_label='class')
    for (key, label) in [('cabinet_path', 'icl038_cabinet'), ('board_path', 'icl038_board')]:
        add_update_semantics(episode.stage.GetPrimAtPath(episode.layout[key]), label, type_label='class')
    camera = episode.result['camera_contract']['cam_head']
    product = rep.create.render_product(camera['path'], tuple(camera['resolution']), force_new=True, name='ICL038HardQualityAudit')
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    segmentation = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
    rgb.attach([product.path])
    segmentation.attach([product.path])
    try:
        for _ in range(32):
            episode.env.sim.sim.render()
        pixels = np.asarray(rgb.get_data())[..., :3].copy()
        payload = segmentation.get_data()
        data = np.asarray(payload['data']).reshape(pixels.shape[:2])
        labels = payload['info']['idToLabels']
        masks = {r['label']: np.zeros(data.shape, bool) for r in records}
        table = np.zeros(data.shape, bool)
        task_mask = np.zeros(data.shape, bool)
        for (value, info) in labels.items():
            classes = [x.strip() for x in info.get('class', '').split(',')]
            for name in masks:
                if name in classes:
                    masks[name] |= data == int(value)
            if 'icl038_table' in classes:
                table |= data == int(value)
            if any((name in classes for name in ('icl038_cabinet', 'icl038_board'))):
                task_mask |= data == int(value)
        clutter = np.logical_or.reduce(list(masks.values()))
        available = table | clutter
        if pixels.shape != (480, 640, 3) or not available.any():
            raise ValueError('Missing actual shared head RGB/semantic masks')
        occupied = 0
        for (gx, gy) in product_grid():
            cell = clutter[gy * 160:(gy + 1) * 160, gx * 160:(gx + 1) * 160]
            occupied += int(cell.sum() >= LIMITS.min_object_pixels)
        from core.common.task_hard import head_rectangle
        (low, high) = rendered_bounds(episode.stage, table_path)
        rectangle = head_rectangle(low, high, episode.env._official_scene_profile.camera)
        projected_area = max(1.0, float(np.prod(np.maximum(0.0, np.minimum(rectangle[2:], 1.0) - np.maximum(rectangle[:2], 0.0)))) * 640 * 480)
        measurement = dict(measurement='actual_rendered_semantic_masks', object_count=len(records), visible_pixels_per_object={k: int(v.sum()) for (k, v) in masks.items()}, clutter_coverage_of_table=float(clutter.sum() / available.sum()), full_table_bbox_projection_coverage=float(clutter.sum() / projected_area), occupied_grid_cells=occupied, mesh_table_contacts=contacts, geometry=dict(passed=True, method='exact_mesh_support_and_conservative_AABB_pairs'), robot_geometry=dict(passed=episode.hard_guard.report['status'] == 'passed', method=episode.hard_guard.report['method']))
        combined = clutter | task_mask
        rich_cells = sum((int(combined[gy * 160:(gy + 1) * 160, gx * 160:(gx + 1) * 160].sum()) >= 40 for (gx, gy) in product_grid()))
        measurement['task_and_clutter_occupied_grid_cells'] = rich_cells
        assessment = assess_rendered_layout(measurement, limits=LIMITS)
        if rich_cells < 9:
            assessment['issues'].append('task_and_clutter_need_nine_grid_cells')
            assessment['passed'] = False
        Image.fromarray(pixels).save(out / 'hard_initial_rgb.png')
        np.savez_compressed(out / 'hard_initial_masks.npz', **masks, table=table, task=task_mask)
        atomic_json(out / 'hard_render_quality.json', dict(measurement=measurement, assessment=assessment))
        episode.result['hard_render_quality'] = assessment
        if not assessment['passed']:
            raise ValueError('Hard full-scene quality rejected: ' + ', '.join(assessment['issues']))
    finally:
        rgb.detach([product.path])
        segmentation.detach([product.path])
        product.destroy()

def product_grid():
    return product(range(4), range(3))

class HardEpisode(clean.Episode):
    backend_type = HardBackend

    def _init_task_planner(self):
        super()._init_task_planner()
        apply_scene(self)

    def set_style(self, mode):
        if mode != 'hard' or not hasattr(self, 'hard_plan'):
            raise ValueError('Hard episode must use the complete shared Hard scene')

    def record_state(self):
        if hasattr(self, 'hard_guard'):
            self.hard_guard.check()
        super().record_state()

    def run(self):
        self.hard_guard = MeasuredGuard(self)
        self.hard_guard.check()
        self.result['hard_runtime_validation'] = self.hard_guard.report
        inspect_scene(self)
        super().run()

    def close(self):
        super().close()
        files = ['hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json', 'hard_asset_fidelity.json', 'hard_initial_rgb.png', 'hard_initial_masks.npz', 'hard_render_quality.json']
        files += [p.name for p in self.args.output_dir.glob('asset_composition_*.usda')]
        table = getattr(self, 'hard_plan', {}).get('table', {}).get('texture_file')
        if table:
            files.append(table)
        self.result['hard_evidence_sha256'] = {name: file_sha256(self.args.output_dir / name) for name in files if (self.args.output_dir / name).is_file()}
