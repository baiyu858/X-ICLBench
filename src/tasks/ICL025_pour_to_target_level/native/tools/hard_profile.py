"""ICL025 Hard profile, from reviewed human anchors and the shared Hard runtime."""
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math

import numpy as np

from scene import ROOT, VESSELS, write_json
from shared_runtime.camera_profile import (
    OFFICIAL_CAMERA_BACK_M, OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG,
    OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M, OFFICIAL_TABLETOP_HEIGHT_M,
)
from shared_runtime.clutter_selection import build_task_clutter_pool, clutter_config_for_episode
from shared_runtime.curobo_planning import quaternion
from shared_runtime.distractor_assets import DEFAULT_CATALOG, load_distractor_catalog
from shared_runtime.hard_quality import QualityLimits, assess_rendered_layout
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.table_appearance import sample_table_appearance

BATCH = ROOT / 'hard_collection'
CATALOG = DEFAULT_CATALOG.parent / 'unified/catalog.json'
HUMAN_LAYOUTS = ROOT / 'layouts/human_hard_layouts.json'
TRAIN = ('starfruit', 'mandarin', 'peach', 'mango', 'pumpkin', 'green_long_pepper',
         'xylophone', 'button_green', 'button_yellow', 'strawberry', 'carrot', 'green_pepper',
         'pen', 'remote_control', 'earbud_case')
EVAL = TRAIN[:10] + ('toy_car', 'rubiks_cube', 'mouse', 'scissors', 'pencil_case')
STYLES_BY_HUMAN_FAMILY = {
    'red_diamond': 'red_white_diamond', 'sage_woven': 'sage_white_woven',
    'yellow_woven': 'yellow_white_woven', 'warm_solid': 'beige',
    'blue_solid': 'blue', 'purple_solid': 'purple',
}
TABLE_Y = (OFFICIAL_HEAD_HEIGHT_ABOVE_TABLE_M *
           math.tan(math.radians(OFFICIAL_CAMERA_PITCH_FROM_VERTICAL_DEG)) - OFFICIAL_CAMERA_BACK_M)
# The human ICL025 set uses small fruit, pucks and flat props in a broader pickup zone.
LIMITS = QualityLimits(max_count=11, min_table_coverage=.03)
CLEARANCE_M = .008


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def freeze_batch():
    """Freeze the shared light schedule closest to the measured human color shifts."""
    from shared_runtime.hard_lighting import build_hard_lighting_schedule

    layouts = json.loads(HUMAN_LAYOUTS.read_text())
    codes = {'native': 0, 'red': 1, 'green': 2, 'blue': 3}
    colors = np.array([r['observed_table_rgb_srgb'] for r in layouts])
    chroma = np.log(np.maximum(colors, .03))
    chroma -= chroma.mean(axis=1, keepdims=True)
    families = np.array([r['tabletop_family'] for r in layouts])
    residual = chroma.copy()
    for family in STYLES_BY_HUMAN_FAMILY:
        region = families == family
        residual[region] -= np.median(chroma[region], axis=0)
    residual /= max(.055, float(np.quantile(np.linalg.norm(residual, axis=1), .80)))
    residual = np.clip(residual, -1.5, 1.5)
    scores = np.column_stack([.27 * (1 - np.minimum(np.linalg.norm(residual, axis=1), 1.)), residual])
    best = None
    for seed in range(25025, 25025 + 4096):  # same search range length as ICL024
        candidate = build_hard_lighting_schedule(seed)
        code = [codes[a['color_name']] for a in candidate['assignments']]
        score = float(scores[np.arange(75), code].sum())
        if best is None or score > best[0]:
            best = score, candidate
    score, schedule = best
    pool = build_task_clutter_pool('ICL025_pour_to_target_level', train_ids=TRAIN, eval_ids=EVAL,
                                  seed=25025, catalog_path=CATALOG)
    BATCH.mkdir(exist_ok=True)
    write_json(BATCH / 'batch_plan.json', {
        'source_layouts_sha256': hashlib.sha256(HUMAN_LAYOUTS.read_bytes()).hexdigest(),
        'method': 'shared_schedule_maximizing_within_tabletop_family_rgb_affinity',
        'score': score, 'schedule': schedule, 'pool': pool, 'limits': asdict(LIMITS),
        'human_light_evidence': {r['session_id']: {'preview_video_id': r['preview_video_id'],
                                  'observed_table_rgb_srgb': colors[i].tolist(),
                                  'relative_chromatic_shift': residual[i].tolist()}
                                  for i, r in enumerate(layouts)},
    })


@lru_cache(maxsize=1)
def batch_context():
    batch = json.loads((BATCH / 'batch_plan.json').read_text())
    if batch['source_layouts_sha256'] != hashlib.sha256(HUMAN_LAYOUTS.read_bytes()).hexdigest():
        raise ValueError('Frozen Hard batch and human layout source hashes differ')
    return batch, load_distractor_catalog(CATALOG)


@lru_cache(maxsize=2)
def clutter_split_config(evaluation):
    batch, _ = batch_context()
    return clutter_config_for_episode(batch['pool'], 50 if evaluation else 0, catalog_path=CATALOG)


def anchor_assets(assets, observation):
    """Match identities first, then reuse unmatched observed positions."""
    from scipy.optimize import linear_sum_assignment

    slots = np.asarray([x['table_xy_m'] for x in observation]) + [0., TABLE_Y]
    order = [x['apparent_type'] for x in observation]
    palette = np.asarray([x['observed_rgb_srgb'] for x in observation])
    colors = np.asarray([a.get('color_rgb', [.48, .5, .49]) for a in assets])
    costs = 2. * np.asarray([[a['id'] != x for x in order] for a in assets])
    costs += np.linalg.norm(colors[:, None] - palette[None, :], axis=2)
    sources, targets = linear_sum_assignment(costs)
    return {int(a): (slots[b], int(b)) for a, b in zip(sources, targets)}


def place_assets(seed, variation, assets, anchors, bounds, z, protected, camera, evaluation, previous=None):
    """Pack approved meshes as near to the matched human anchors as clearance permits."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(np.random.SeedSequence([seed, variation, 25]))
    bounds = np.asarray(bounds)
    guard = np.asarray(protected)
    free_points = rng.uniform(bounds[:2], bounds[2:], size=(2600, 2))
    camera_rotation = Rotation.from_quat(np.roll(camera.quaternion_wxyz, -1)).as_matrix()
    camera_position = np.asarray(camera.position)
    options = []
    for index, asset in enumerate(assets):
        anchor, source_index = anchors.get(index, (None, None))
        saved = previous.get(asset['id']) if previous else None
        preferred = np.asarray(saved['position_xyz_m'][:2]) if saved else anchor
        xy = free_points
        if preferred is not None:
            xy = np.vstack((preferred, preferred + rng.normal(0, .035, (150, 2)),
                            preferred + rng.normal(0, .113, (260, 2)), free_points))
        scale = (saved['scale'] if saved else
                 min((.168 if evaluation else .155) / max(asset['size_m'][:2]), 1.) * rng.uniform(.87, 1.02))
        dims = np.asarray(asset['size_m']) * scale
        radius = float(np.linalg.norm(dims[:2]) / 2.)
        yaw = saved['yaw_deg'] if saved else float(rng.uniform(-180., 180.))
        cosine, sine = np.abs([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        extent = np.array([[cosine, sine], [sine, cosine]]) @ (dims[:2] * .5)
        margin = extent + CLEARANCE_M
        xy = xy[np.all((xy >= bounds[:2] + margin) & (xy <= bounds[2:] - margin), axis=1)]
        delta = xy[:, None] - np.clip(xy[:, None], guard[:, :2], guard[:, 2:])
        xy = xy[np.all(np.any(np.abs(delta) > margin, axis=2), axis=1)]
        corners = np.asarray(list(product((-extent[0], extent[0]), (-extent[1], extent[1]), (z, z+dims[2]))))
        points = np.column_stack((xy, np.zeros(len(xy))))[:, None] + corners
        rays = (points - camera_position) @ camera_rotation
        depth = np.maximum(-rays[..., 2], .001)
        u = .5 + rays[..., 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm
        v = .5 - rays[..., 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm
        xy = xy[np.all((-rays[..., 2] > .03) & (u > .008) & (u < .992) & (v > .008) & (v < .992), axis=1)]
        if not len(xy):
            raise ValueError(f"No in-frame Hard placement: {asset['id']}")
        # Unmatched extras go toward open peripheral regions.
        cost = (np.linalg.norm(xy-preferred, axis=1) if preferred is not None
                else .34 - np.abs(xy[:, 0]) * .35)
        options.append((asset, xy, cost, scale, dims, radius, anchor, source_index, yaw, extent))
    options.sort(key=lambda row: len(row[1]) / (.01 + row[5]))
    for attempt in range(48):
        placed = []
        for asset, xy, cost, scale, dims, radius, anchor, source_index, yaw, extent in options:
            valid = np.ones(len(xy), bool)
            for item in placed:
                distance = np.abs(xy - item['position_xyz_m'][:2])
                valid &= np.any(distance > extent + item['max_xy_half_extent_m'] + CLEARANCE_M, axis=1)
            candidates = np.flatnonzero(valid)
            if not len(candidates):
                break
            rank = cost[candidates] + rng.random(len(candidates)) * (.002 + attempt * .005)
            point = xy[candidates[np.argmin(rank)]]
            placed.append({'asset': asset, 'scale': float(scale), 'size_m': dims.tolist(),
                           'position_xyz_m': [*point.tolist(), z], 'yaw_deg': yaw,
                           'footprint_radius_m': radius, 'source_anchor_index': source_index,
                           'max_xy_half_extent_m': extent.tolist(),
                           'source_anchor_world_xy_m': None if anchor is None else anchor.tolist(),
                           'source_anchor_displacement_m': None if anchor is None else float(np.linalg.norm(point-anchor))})
        if len(placed) == len(assets):
            return placed
    raise ValueError('Could not place all Hard clutter outside the protected pickup and transfer corridors')


def apply_profile(env, args, scene, human):
    from shared_runtime.hard_scene import apply_hard_scene, sample_hard_scene
    from shared_runtime.hard_scene_usd import world_bounds
    from shared_runtime.native_x5 import robot_root

    batch, catalog = batch_context()
    index = int(human['session_id'].split('_')[-1])
    batch_seed = batch['schedule']['batch_seed']
    style = STYLES_BY_HUMAN_FAMILY[human['tabletop_family']]
    config = replace(clutter_split_config(index >= 50), table_styles=(style,))
    table = env.scene_manager._tables[0].prim_path
    low, high = world_bounds(env.scene_manager.stage, table)
    bounds = np.r_[low[:2], high[:2]].tolist()
    z = OFFICIAL_TABLETOP_HEIGHT_M
    if abs(high[2] - z) > .001:
        raise ValueError(f'The native tabletop is {high[2]:.6f} rather than {z:.6f} m')
    protected = []
    for label, radius in [('bottle', .107), ('cup', .094)]:
        p = np.asarray(scene['initial'][label+'_xyz_m'][:2])
        protected.append(np.r_[p-radius, p+radius].tolist())
        # Grasp approach from the robot side; the later transfer rises above the clutter.
        protected.append([p[0]-.076, min(p[1]-.17, -.25), p[0]+.076, p[1]+.038])
    # Cover the wrist approach and the nearly vertical final cup placement.
    protected.append([-.186, -.30, .186, .085])
    previous_stage = None
    if args.replay:
        original = json.loads((args.replay / 'hard_scene.json').read_text())
        original_layer = args.replay / original['overrides_file']
        original_catalog = args.replay / original['catalog']['snapshot_file']
        if (original['plan_sha256'] != scene['hard_plan_sha256']
                or original['source_preview_video_id'] != human['preview_video_id']
                or hashlib.sha256(original_layer.read_bytes()).hexdigest() != original['overrides_sha256']
                or hashlib.sha256(original_catalog.read_bytes()).hexdigest() != original['catalog']['sha256']):
            raise ValueError('The saved Hard scene or catalog no longer matches the capture')
        protected = original['placement']['protected_regions']
    else:
        stage = env.scene_manager.stage
        for robot in env.robot_manager.robot_key:
            root = robot_root(robot, stage)
            for link in robot.body_names:
                path = f'{root}/{link}'
                if stage.GetPrimAtPath(path):
                    a, b = world_bounds(stage, path)
                    if a[2] < z+.105 and b[2] > z and b[1] > low[1]:
                        protected.append(np.r_[a[:2]-.006, b[:2]+.006].tolist())
        history_file = BATCH / 'history.json'
        history = json.loads(history_file.read_text()).get(human['session_id'], []) if history_file.is_file() else []
        clearance_failures = {}
        for tried in history:
            evidence_path = Path(tried['attempt']) / 'hard_clearance_failure.json'
            if evidence_path.is_file():
                evidence = json.loads(evidence_path.read_text())
                name = evidence['obstacle']
                clearance_failures[name] = clearance_failures.get(name, 0) + 1
                a, b = np.asarray(evidence['blocked_bounds_world_m'])
                margin = .016 + .014 * min(3, clearance_failures[name]-1)
                protected.append(np.r_[a[:2]-margin, b[:2]+margin].tolist())
        if history:
            preceding = Path(history[-1]['attempt'])
            if (preceding / 'hard_clearance_failure.json').is_file():
                previous_stage = json.loads((preceding / 'hard_scene.json').read_text())
    camera = env._official_scene_profile.camera
    approved = {a['id']: a for a in catalog['assets']}

    def sampler(seed, **kwargs):
        if args.replay or args.recapture_from:
            source_dir = args.replay or args.recapture_from
            plan = json.loads((source_dir / 'hard_scene.json').read_text())
            original_layer = source_dir / plan['overrides_file']
            original_catalog = source_dir / plan['catalog']['snapshot_file']
            if (plan['source_preview_video_id'] != human['preview_video_id']
                    or hashlib.sha256(original_layer.read_bytes()).hexdigest() != plan['overrides_sha256']
                    or hashlib.sha256(original_catalog.read_bytes()).hexdigest() != plan['catalog']['sha256']):
                raise ValueError('Saved Hard scene or catalog failed its source checksum')
            plan['status'] = 'planned'
            if args.recapture_from:
                # Keep the reviewed layout, objects, seeds, clutter placements,
                # and original shared Hard lighting assignment. Correct only
                # the table appearance.
                plan['table'] = sample_table_appearance(seed, {'styles': [style]})
                if plan['table']['kind'] == 'pattern':
                    plan['table']['texture_file'] = 'tablecloth.png'
                for key in ('applied_table', 'overrides_file', 'overrides_sha256'):
                    plan.pop(key, None)
                plan.pop('plan_sha256', None)
                plan['plan_sha256'] = digest(plan)
            return plan
        kwargs.pop('config')
        plan = sample_hard_scene(seed, config=replace(config, distractor_count=(0, 0)), **kwargs)
        evaluation = index >= 50
        variation = scene['hard_placement_variant']
        rng = np.random.default_rng(np.random.SeedSequence([seed, variation, 26]))
        count = int(rng.integers(9, 12))
        observed_ids = {a['apparent_type'] for a in human['observed_clutter']}
        eligible = config.distractor_asset_ids
        weights = np.asarray([3.4 if name in observed_ids else 1. for name in eligible])
        if evaluation:
            eligible_extras = [i for i, name in enumerate(eligible) if name not in TRAIN]
            extra = rng.choice(eligible_extras, 2, replace=False).tolist()
            weights[extra] = 0.
        else:
            extra = []
        selected = extra + rng.choice(len(eligible), count-len(extra), p=weights/weights.sum(), replace=False).tolist()
        assets = [dict(approved[eligible[i]]) for i in selected]
        anchors = anchor_assets(assets, human['observed_clutter'])
        previous = None
        if previous_stage is not None:
            previous = {item['asset']['id']: item for item in previous_stage['distractors']}
            assets = [dict(approved[asset_id]) for asset_id in previous]
            anchors = {i: (np.asarray(item['source_anchor_world_xy_m']), item['source_anchor_index'])
                       for i, item in enumerate(previous.values()) if item['source_anchor_index'] is not None}
        plan['distractors'] = place_assets(seed, variation, assets, anchors, bounds, z, protected,
                                           camera, evaluation, previous=previous)
        plan['previous_clutter_plan_sha256'] = None if previous_stage is None else previous_stage['plan_sha256']
        plan['config'] = asdict(config)
        plan['catalog'] = {k: catalog[k] for k in ('path', 'sha256', 'schema_version')}
        plan['source_preview_video_id'] = human['preview_video_id']
        plan['source_tabletop_family'] = human['tabletop_family']
        plan['source_lighting_reference'] = batch['human_light_evidence'][human['session_id']]
        plan['observed_clutter_count'] = len(human['observed_clutter'])
        plan['placement_variant'] = variation
        plan.pop('plan_sha256')
        plan['plan_sha256'] = digest(plan)
        return plan

    plan = apply_hard_scene(env, args.output, scene['seed'], episode_index=index, batch_seed=batch_seed,
                            table_bounds_xy=bounds, tabletop_z=z, protected_regions=protected, config=config,
                            scene_sampler=sampler, preserve_failed_layer=True)
    if args.replay:
        if (plan['plan_sha256'] != original['plan_sha256']
                or plan['lighting_generalization'] != original['lighting_generalization']
                or plan['applied_table'] != original['applied_table']
                or not np.allclose([item['actual_bounds_world_m'] for item in plan['distractors']],
                                   [item['actual_bounds_world_m'] for item in original['distractors']],
                                   atol=.00001, rtol=0)):
            raise ValueError('Replay Hard plan differs from the capture')
    scene['hard_plan_sha256'] = plan['plan_sha256']
    return plan


def create_guard(env, plan, output=None):
    from pxr import UsdGeom
    from shared_runtime.native_x5 import robot_root
    from shared_runtime.task_hard import RuntimeGuard

    objects = {obj.instance_config['label']: obj for obj in
               env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()
               if obj.instance_config['label'] in ('bottle', 'cup')}
    stage_guard = RuntimeGuard(SimpleNamespace(native_env=env, manager=env.robot_manager),
                               objects, plan, env._official_scene_profile.camera)
    xforms = UsdGeom.XformCache()

    def local_corners(path):
        origin = np.asarray(xforms.GetLocalToWorldTransform(stage_guard.stage.GetPrimAtPath(path)))
        inverse = np.linalg.inv(origin)
        return np.concatenate([(corners @ np.asarray(xforms.GetLocalToWorldTransform(prim)) @ inverse)[:, :3]
                               for prim, corners in stage_guard.geometry[path]])

    robot_corners = []
    for robot in env.robot_manager.robot_key:
        root = robot_root(robot, stage_guard.stage)
        link_geometry = [(index, name, local_corners(f'{root}/{name}'))
                         for index, name in enumerate(robot.body_names)
                         if f'{root}/{name}' in stage_guard.geometry]
        if not {'base_link', 'link6', 'link7', 'link8'} <= {row[1] for row in link_geometry}:
            raise ValueError(f'Hard clearance lacks PhysX geometry on the gripper or base: {root}')
        robot_corners.append((robot, root, link_geometry))
    cup_corners = {label: local_corners(obj.prim_path) for label, obj in objects.items()}
    guard = PhysXClutterGuard(env, robot_corners, cup_corners, stage_guard.obstacles, output)
    guard.check()
    return guard


class PhysXClutterGuard:
    """Transform certified geometry from measured PhysX poses with Fabric enabled."""

    def __init__(self, env, robot_corners, cup_corners, obstacles, output):
        self.env = env
        self.output = output
        self.episode = SimpleNamespace(step_count=0)
        self.robots = robot_corners
        self.cups = cup_corners
        self.obstacles = np.asarray([bounds for _, bounds in obstacles])
        self.ids = [name for name, _ in obstacles]
        self.report = {'status': 'pending', 'method': 'measured_physx_link_and_vessel_AABB_v1',
                       'checked_physics_steps': 0, 'links_checked': sum(len(row[2]) for row in self.robots),
                       'continuous_collision_certified': False}

    def check(self):
        from scipy.spatial.transform import Rotation
        from expert import object_pose
        from shared_runtime.native_x5 import numpy_value

        clouds = []
        for robot, root, geometry in self.robots:
            poses = numpy_value(robot.data.body_link_pose_w[0])
            rotation = Rotation.from_quat(np.roll(poses[:, 3:7], -1, axis=1)).as_matrix()
            clouds.extend((f'{root}/{name}', local @ rotation[i].T + poses[i, :3])
                          for i, name, local in geometry)
        for label, local in self.cups.items():
            position, rotation = object_pose(self.env, label)
            clouds.append((label, local @ rotation.T + position))
        for name, points in clouds:
            low, high = points.min(axis=0), points.max(axis=0)
            overlaps = np.flatnonzero(np.all(np.minimum(high, self.obstacles[:, 1])
                                             > np.maximum(low, self.obstacles[:, 0]), axis=1))
            if len(overlaps):
                self.report.update(status='failed', obstacle=self.ids[overlaps[0]], link_or_vessel=name,
                                   step=self.episode.step_count,
                                   blocked_bounds_world_m=[low.tolist(), high.tolist()])
                if self.output is not None:
                    write_json(self.output / 'hard_clearance_failure.json', self.report)
                raise ValueError(f"Hard clutter enters measured PhysX bounds: {self.ids[overlaps[0]]} / {name}"
                                 f" at step {self.episode.step_count}")
        self.report['status'] = 'passed'
        self.report['checked_physics_steps'] += 1


class HardCuroboBackend(NativeCuroboBackend):
    """Use certified clutter extents in the native planner's world frame."""

    def __init__(self, episode, guard):
        self.clutter = list(zip(guard.ids, guard.obstacles, strict=True))
        super().__init__(episode)
        episode.result['planner_clutter_proxy_count'] = len(self.clutter)

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        base = self.env.arms[index].kine.base
        inverse_rotation = base[:3, :3].T
        for asset_id, (low, high) in self.clutter:
            center = inverse_rotation @ ((low + high) * .5 - base[:3, 3])
            model['cuboid'][f'hard_{asset_id}'] = {
                'dims': (high - low + .004).tolist(),
                'pose': center.tolist() + quaternion(inverse_rotation),
            }
        return model


@lru_cache(maxsize=2)
def vessel_envelope(label):
    rings = np.asarray(VESSELS[label]['rings'])
    heights = np.unique(np.r_[rings[:, 0], np.linspace(0., rings[-1, 0], 15)])
    radius = np.interp(heights, rings[:, 0], rings[:, 1])
    angles = np.linspace(0., 2*np.pi, 32, endpoint=False)
    x = radius[:, None] * np.cos(angles)
    y = radius[:, None] * np.sin(angles)
    points = np.stack((x, y, np.broadcast_to(heights[:, None], x.shape)), axis=-1).reshape(-1, 3)
    return rings, points


def check_pour_vessel_clearance(arm, path, held_bottle, target_pose):
    """Screen the two vessel envelopes along the planned wrist motion."""
    _, offset, local_rotation = held_bottle
    target_position, target_rotation = target_pose
    cup_rings, cup_points = vessel_envelope('cup')
    bottle_rings, bottle_points = vessel_envelope('bottle')
    cup_world = cup_points @ target_rotation.T + target_position
    samples = np.concatenate((path, (path[:-1]+path[1:])*.5))
    fk = np.asarray([arm.kine.fk(q) for q in samples])
    bottle_rotation = fk[:, :3, :3] @ local_rotation
    bottle_center = fk[:, :3, :3] @ offset + fk[:, :3, 3]

    def inside(points, rings):
        height = points[..., 2]
        radius = np.interp(height, rings[:, 0], rings[:, 1])
        return np.any((height > -.002) & (height < rings[-1, 0]+.002)
                      & (np.linalg.norm(points[..., :2], axis=-1) < radius+.002))

    bottle_world = bottle_points @ bottle_rotation.transpose(0, 2, 1) + bottle_center[:, None]
    if (inside((bottle_world - target_position) @ target_rotation, cup_rings)
            or inside((cup_world - bottle_center[:, None]) @ bottle_rotation, bottle_rings)):
        raise RuntimeError('held vessel envelopes intersect along the cuRobo path')


def inspect_render(env, plan, guard, out):
    """Verify physical support and head-camera semantic pixels before moving."""
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics
    from PIL import Image

    stage = env.scene_manager.stage
    table = env.scene_manager._tables[0].prim_path
    bounds = np.asarray([r['actual_bounds_world_m'] for r in plan['distractors']])
    ids = [r['asset']['id'] for r in plan['distractors']]
    for i, j in combinations(range(len(bounds)), 2):
        if np.all(np.minimum(bounds[i, 1], bounds[j, 1]) > np.maximum(bounds[i, 0], bounds[j, 0])):
            raise ValueError(f'Clutter meshes overlap: {ids[i]} and {ids[j]}')
    contacts = [{'asset_id': a, 'minimum_mesh_above_table_m': float(b[0, 2]-OFFICIAL_TABLETOP_HEIGHT_M)}
                for a, b in zip(ids, bounds)]
    labels = [f'icl025_clutter_{a}' for a in ids]
    for label, item in zip(labels, plan['distractors']):
        add_update_semantics(stage.GetPrimAtPath(item['prim_path']), label, type_label='class')
    add_update_semantics(stage.GetPrimAtPath(table), 'icl025_table', type_label='class')
    camera = env._official_scene_profile.camera
    head = list(env.camera_manager.camera_names[0]).index(camera.camera_name)
    view = env.capture_manager.tiled_cameras[head]
    render_path = env.capture_manager.tiled_render_products[head].path
    rgb = view._annotators['rgba']
    segmentation = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
    segmentation.attach(render_path)
    try:
        for _ in range(24):
            env.sim.sim.render()
        pixels = np.asarray(rgb.get_data(device='cpu'))[..., :3].copy()
        payload = segmentation.get_data(device='cpu')
        data = np.asarray(payload['data']).reshape(pixels.shape[:2])
        masks = {label: np.zeros(data.shape, bool) for label in labels + ['icl025_table']}
        for value, info in payload['info']['idToLabels'].items():
            for label in info.get('class', '').split(','):
                if label.strip() in masks:
                    masks[label.strip()] |= data == int(value)
        tabletop = masks.pop('icl025_table')
        clutter = np.logical_or.reduce(list(masks.values()))
        available = clutter | tabletop
        if pixels.shape != (480, 640, 3) or not available.any():
            raise ValueError('The shared head camera lacks actual Hard segmentation')
        occupied = sum(int(clutter[y:y+160, x:x+160].sum() >= LIMITS.min_object_pixels)
                       for y in (0, 160, 320) for x in (0, 160, 320, 480))
        measurement = {'measurement': 'actual_rendered_semantic_masks', 'object_count': len(ids),
                       'visible_pixels_per_object': {a: int(masks[k].sum()) for a, k in zip(ids, labels)},
                       'clutter_coverage_of_table': float(clutter.sum() / available.sum()),
                       'occupied_grid_cells': occupied, 'mesh_table_contacts': contacts,
                       'geometry': {'passed': True, 'method': 'certified USD mesh support and AABB pairs'},
                       'robot_geometry': {'passed': guard.report['status'] == 'passed',
                                          'method': guard.report['method']}}
        assessment = assess_rendered_layout(measurement, limits=LIMITS)
        write_json(out / 'hard_render_quality.json', {'measurement': measurement, 'assessment': assessment})
        Image.fromarray(pixels).save(out / 'hard_initial_rgb.jpg', quality=91)
        if not assessment['passed']:
            raise ValueError(f"Hard rendered clutter rejected: {', '.join(assessment['issues'])}")
        return assessment
    finally:
        segmentation.detach(render_path)


def audit_hard(directory, episode, source):
    plan = json.loads((directory / 'hard_scene.json').read_text())
    evidence = json.loads((directory / 'hard_render_quality.json').read_text())
    catalog = plan['catalog']
    layer = directory / plan['overrides_file']
    config = plan['config']
    split = 'train' if int(source['session_id'].split('_')[-1]) < 50 else 'eval'
    ids = {item['asset']['id'] for item in plan['distractors']}
    expected_style = STYLES_BY_HUMAN_FAMILY[source['tabletop_family']]
    expected_kind = 'pattern' if expected_style in ('red_white_diamond', 'sage_white_woven',
                                                     'yellow_white_woven') else 'solid'
    schedule = json.loads((BATCH / 'batch_plan.json').read_text())['schedule']
    index = int(source['session_id'].split('_')[-1])
    lighting = {**schedule['assignments'][index],
                **{key: schedule[key] for key in ('batch_seed', 'policy_version', 'schedule_sha256')}}
    allowed_styles = {expected_style}
    if expected_kind == 'solid':
        allowed_styles.add(expected_style + '_solid')
        rgb = sample_table_appearance(source['seed'], {'styles': [expected_style]})['base_color_rgb']
        if list(rgb) != plan['table']['base_color_rgb']:
            raise ValueError(f'{directory}: unexpected solid table color')
    if (plan['status'] != 'applied' or plan['seed'] != source['seed']
            or plan['source_preview_video_id'] != source['preview_video_id']
            or plan['source_tabletop_family'] != source['tabletop_family']
            or plan['plan_sha256'] != episode['hard_plan_sha256']
            or plan['table']['style'] not in allowed_styles or plan['table']['kind'] != expected_kind
            or (expected_kind == 'pattern' and plan['table']['texture_file'] != 'tablecloth.png')
            or (expected_kind == 'solid' and plan['table']['texture_file'] is not None)
            or plan['lighting_generalization'] != lighting
            or plan['lighting'][0]['color_name'] != lighting['color_name']
            or plan['lighting'][0]['actual_color_rgb'] !=
               (lighting['color_rgb'] or [1.0, 1.0, 1.0])
            or plan['applied_table']['verified_geometry_count'] < 1
            or plan['placement']['tabletop_z'] != OFFICIAL_TABLETOP_HEIGHT_M
            or config['clutter_split'] != split or not 9 <= len(ids) <= 11
            or not ids <= set(config['distractor_asset_ids'])
            or (split == 'eval' and len(ids - set(TRAIN)) < 2)
            or hashlib.sha256(layer.read_bytes()).hexdigest() != plan['overrides_sha256']
            or hashlib.sha256((directory / catalog['snapshot_file']).read_bytes()).hexdigest() != catalog['sha256']
            or not assess_rendered_layout(evidence['measurement'], limits=LIMITS)['passed']
            or episode['hard_runtime_validation']['status'] != 'passed'
            or episode['hard_runtime_validation']['checked_physics_steps'] < 20):
        raise ValueError(f'{directory}: Hard scene provenance, support, visibility or motion verification failed')
    return {'plan_sha256': plan['plan_sha256'], 'clutter_count': len(ids), 'split': split,
            'light': plan['lighting_generalization']['color_name'], 'table_family': plan['source_tabletop_family'],
            'clutter_coverage': evidence['measurement']['clutter_coverage_of_table']}


def audit_red_target(directory, episode, reader_type):
    """Identify opaque red liquid inside the measured target rather than red scene props."""
    from scipy.spatial.transform import Rotation
    from shared_runtime.official_scene import DEFAULT_SCENE_PROFILE
    from shared_runtime.task_hard import head_rectangle

    # The final sample follows the stationary hold after putting both cups down.
    with (directory / 'trajectory.jsonl').open() as trace:
        for line in trace:
            final = line
    state = json.loads(final)['objects']['cup']
    position = np.asarray(state['position_m'])
    attitude = Rotation.from_quat(np.roll(state['quaternion_wxyz'], -1)).as_matrix()
    center = position + attitude[:, 2] * episode['final_fluid']['cup_level_m']
    camera = DEFAULT_SCENE_PROFILE.camera
    xy = head_rectangle(center, center, camera)[:2] * camera.resolution
    x, y = np.rint(xy).astype(int)
    if not 8 <= x < 632 or not 8 <= y < 472:
        raise ValueError('The measured liquid surface is outside the shared head camera')
    metadata = episode['camera_videos']['cam_head']
    reader = reader_type(directory / metadata['file'])
    peak = 0
    try:
        for i, frame in enumerate(reader):
            if i >= metadata['frames'] - 12 and i % 3 == 0:
                pixels = frame.to_ndarray(format='rgb24')[y-8:y+9, x-8:x+9].astype(np.int16)
                r, g, b = np.moveaxis(pixels, -1, 0)
                opaque_red = (r > 135) & (r > g * 2.7) & (r > b * 2.2)
                peak = max(peak, int(opaque_red.sum()))
    finally:
        reader.close()
    if peak < 20:
        raise ValueError(f'Opaque red liquid not visible inside the final target cup at {(x, y)}: {peak} pixels')
    return {'projected_center_px': [int(x), int(y)], 'peak_opaque_red_pixels': peak,
            'roi_size_px': 17, 'observed_frames': 'final stationary head camera frames'}


if __name__ == '__main__':
    freeze_batch()
