"""Measure the settled native scene using real head RGB and semantic pixels."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import numpy as np

def qualify(ep):
    import cv2
    import omni.replicator.core as rep
    from isaacsim.core.utils.semantics import add_update_semantics
    env = ep.native_env
    stage = env.scene_manager.stage
    records = env.quality_dynamic_clutter

    def tag(path, label):
        add_update_semantics(stage.GetPrimAtPath(path), label, type_label='class')
    for r in records:
        tag(r['path'], 'icl060_clutter_' + r['name'])
    tag(env.scene_manager._tables[0].prim_path, 'icl060_table')
    tag(ep.bin_obj.prim_path, 'icl060_task')
    for obj in ep.native_objects.values():
        tag(obj.prim_path, 'icl060_task')
    for i in (0, 1):
        tag(f'/World/envs/env_0/robot{i}', 'icl060_robot')
    camera = '/World/envs/env_0/Camera_0/cam_head'
    if not stage.GetPrimAtPath(camera):
        raise ValueError('Official head camera missing')
    product = rep.create.render_product(camera, (640, 480), force_new=True, name='ICL060QualityHead')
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
        labels = annotation['info']['idToLabels']
        clutter = np.zeros(data.shape, bool)
        table = clutter.copy()
        task = clutter.copy()
        robot = clutter.copy()
        counts = {r['name']: 0 for r in records}
        for (value, label) in labels.items():
            mask = data == int(value)
            for name in [s.strip() for s in label.get('class', '').split(',')]:
                if name.startswith('icl060_clutter_'):
                    key = name[len('icl060_clutter_'):]
                    clutter |= mask
                    if key in counts:
                        counts[key] += int(mask.sum())
                elif name == 'icl060_table':
                    table |= mask
                elif name == 'icl060_task':
                    task |= mask
                elif name == 'icl060_robot':
                    robot |= mask
        usable = (table | clutter) & ~task & ~robot
        denominator = int(usable.sum())
        coverage = float((clutter & usable).sum() / max(denominator, 1))
        cells = [int(tile.sum()) for row in np.array_split(clutter, 3, axis=0) for tile in np.array_split(row, 4, axis=1)]
        reasons = []
        if denominator < 1000:
            reasons.append('visible_table_mask_missing')
        if not 9 <= len(counts) <= 18:
            reasons.append('count_outside_9_to_18')
        if min(counts.values()) < 40:
            reasons.append('object_below_40_visible_pixels')
        if coverage < 0.12:
            reasons.append('coverage_below_12_percent')
        if sum((x >= 50 for x in cells)) < 6:
            reasons.append('occupied_grid_cells_below_6')
        image = ep.args.output_dir / 'quality_initial_head.png'
        cv2.imwrite(str(image), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        result = dict(passed=not reasons, measurement='actual_settled_native_head_RGB_and_semantic_masks', object_count=len(counts), visible_pixels_per_object=counts, clutter_coverage_of_table=coverage, occupied_grid_cells=sum((x >= 50 for x in cells)), grid_clutter_pixels=cells, usable_table_pixels=denominator, image=str(image), reasons=reasons)
        ep.result['dynamic_clutter_visual_acceptance'] = result
        print('DYNAMIC_CLUTTER_RGB', json.dumps(result), flush=True)
        if reasons:
            raise RuntimeError('Settled dynamic clutter visual acceptance failed: ' + str(reasons))
        return result
    finally:
        rgb.detach([product.path])
        seg.detach([product.path])
        product.destroy()
