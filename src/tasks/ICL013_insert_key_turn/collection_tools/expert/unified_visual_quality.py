"""Per-attempt scene qualification using actual head RGB/masks and visible geometry."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import numpy as np
from core.common.hard_quality import assess_rendered_layout, require_asset_quality, QualityLimits
from core.common.hard_scene_usd import exact_visible_bounds
from core.common.task_hard import rendered_bounds

def qualify(ep, plan, *, evidence_dir=None):
    import cv2
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics
    from pxr import Usd
    from core.common.native_x5 import robot_root
    stage = ep.stage
    env = ep.native_env
    items = plan['distractors']
    contacts = []
    bounds = []

    def tag(path, label):
        with Usd.EditContext(stage, env._shared_hard_layer[1]):
            add_update_semantics(stage.GetPrimAtPath(path), label, type_label='class')
    for (i, item) in enumerate(items):
        a = item['asset']
        require_asset_quality(a.get('quality_certificate', {}), current_sha256=a['sha256'])
        (lo, hi) = exact_visible_bounds(stage, item['prim_path'])
        bounds.append((lo, hi))
        contacts.append(dict(id=a['id'], minimum_mesh_above_table_m=float(lo[2] - plan['placement']['tabletop_z'])))
        tag(item['prim_path'], f't13_clutter_{i}')
    tag(env.scene_manager._tables[0].prim_path, 't13_table')
    for obj in ep.native_objects.values():
        tag(obj.prim_path, 't13_task')
    robots = []
    for key in ep.manager.robot_key:
        root = robot_root(key, stage)
        tag(root, 't13_robot')
        for name in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8'):
            path = root + '/' + name
            if stage.GetPrimAtPath(path):
                robots.append(rendered_bounds(stage, path))
    task = [rendered_bounds(stage, o.prim_path) for o in ep.native_objects.values()]

    def intersects(a, b):
        return bool(np.all(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]) > 0.0001))
    pairs = [(i, j) for i in range(len(bounds)) for j in range(i) if intersects(bounds[i], bounds[j])]
    task_hits = [i for (i, a) in enumerate(bounds) if any((intersects(a, b) for b in task))]
    robot_hits = [i for (i, a) in enumerate(bounds) if any((intersects(a, b) for b in robots))]
    camera = '/World/envs/env_0/Camera_0/cam_head'
    if not stage.GetPrimAtPath(camera):
        raise ValueError('Official head camera missing')
    product = rep.create.render_product(camera, (640, 480), force_new=True, name='T13UnifiedQuality')
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
    rgb.attach([product])
    seg.attach([product])
    try:
        for _ in range(5):
            env.render()
        pixels = np.asarray(rgb.get_data())[:, :, :3]
        annotation = seg.get_data()
        data = np.asarray(annotation['data']).squeeze()
        clutter = np.zeros(data.shape, bool)
        table = clutter.copy()
        excluded = clutter.copy()
        counts = {str(i): 0 for i in range(len(items))}
        for (value, label) in annotation['info']['idToLabels'].items():
            mask = data == int(value)
            names = [s.strip() for s in label.get('class', '').split(',')]
            for name in names:
                if name.startswith('t13_clutter_'):
                    index = name[len('t13_clutter_'):]
                    if index in counts:
                        counts[index] += int(mask.sum())
                        clutter |= mask
                elif name == 't13_table':
                    table |= mask
                elif name in ('t13_task', 't13_robot'):
                    excluded |= mask
        usable = (table | clutter) & ~excluded
        denominator = int(usable.sum())
        cells = [int(t.sum()) for row in np.array_split(clutter & usable, 3) for t in np.array_split(row, 4, axis=1)]
        output = ep.args.output_dir if evidence_dir is None else evidence_dir
        image = output / 'quality_initial_head.png'
        cv2.imwrite(str(image), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        record = dict(proposal_audit=dict(layout_generation=plan.get('layout_generation'), placements=[dict(id=i['asset']['id'], position_xyz_m=i['position_xyz_m'], yaw_deg=i['yaw_deg'], size_m=i['size_m']) for i in items]), measurement='actual_rendered_semantic_masks', object_count=len(items), visible_pixels_per_object=counts, clutter_coverage_of_table=float((clutter & usable).sum() / max(denominator, 1)), occupied_grid_cells=sum((n >= 50 for n in cells)), mesh_table_contacts=contacts, geometry=dict(passed=not pairs and (not task_hits), clutter_intersections=pairs, task_intersections=task_hits), robot_geometry=dict(passed=not robot_hits, intersections=robot_hits), visible_table_pixels=denominator, image=str(image), asset_ids=[a['asset']['id'] for a in items], catalog_sha256=plan['catalog']['sha256'], policy='t13_unified_visible_clutter_v1', limits_reason='Initial task admission uses shared reviewed density baseline; never reduced after a failure')
        report = assess_rendered_layout(record, limits=QualityLimits(min_count=9, max_count=11))
        if denominator < 1000:
            report['passed'] = False
            report['issues'].append('visible_table_mask_missing')
        record['acceptance'] = report
        ep.result['unified_scene_quality'] = record
        (output / 'unified_scene_quality.json').write_text(json.dumps(record, indent=2) + '\n')
        print('T13_UNIFIED_SCENE_QUALITY', json.dumps(report), flush=True)
        if not report['passed']:
            raise ValueError('Unified task scene quality failed: ' + ', '.join(report['issues']))
        return record
    finally:
        rgb.detach([product.path])
        seg.detach([product.path])
        product.destroy()
