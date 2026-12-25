"""Validate Hard coverage, split membership, task execution and file hashes."""
import argparse
from collections import Counter
import math
from statistics import median

from audit_clean import CAMERAS, TARGETS, sha256
from collect import read, save
from collect_hard import DATASET, REPORTS, accepted_rows, frozen_plan


def check_episode(row, slot, pool):
    directory = DATASET/row['directory']
    result = read(directory/'result.json')
    proof = read(directory/'replay.json')
    plan = read(directory/'hard_scene.json')
    appearance = plan['applied_table']
    table = plan['table']
    style = table.get('palette_source', table['style'])
    patterned = style in ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven')
    tablecloth = directory/'table_texture.png'
    if (style not in ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven',
                      'beige', 'purple', 'blue')
            or row['table_palette'] != style
            or table['kind'] != ('pattern' if patterned else 'solid')
            or bool(table.get('texture_file')) != patterned
            or tablecloth.is_file() != patterned
            or (patterned and sha256(tablecloth) != appearance.get('texture_sha256'))):
        raise ValueError(f'{directory}: tabletop does not match the six shared Hard appearances')
    quality = read(directory/'hard_layout_quality.json')
    names = set(quality['visible_pixels_per_object'])
    if (row['count'] != slot['count'] or not quality['assessment']['passed']
            or not quality['surrounding']['passed']
            or names != {item['asset']['id'] for item in plan['distractors']}
            or len(names) != row['count'] or names - set(pool[row['split']])):
        raise ValueError(f'{directory}: invalid split, visibility or clutter membership')
    if (appearance['physics_modified'] or not appearance['verified_geometry_count']
            or plan['lighting_generalization'] != slot['lighting']):
        raise ValueError(f'{directory}: table or light profile differs')
    if any(not item.get('success') or not item.get('replayed_start_confirmed')
           or not item.get('complete_task') or not item.get('hard_quality_passed')
           or item['hard_plan_sha256'] != row['hard_plan_sha256']
           or item['layout_sha256'] != row['layout_sha256']
           or not math.isclose(item['tabletop_z_m'], row['tabletop_z_m'], abs_tol=1e-8)
           or item['replay_deviation_m'] > .025 for item in (result, proof)):
        raise ValueError(f'{directory}: independent execution and scene evidence differ')
    if row.get('clean_layout_sha256', row['layout_sha256']) != slot['layout_sha256']:
        raise ValueError(f'{directory}: Clean source layout differs')
    if row.get('rack_recentered') and not read(directory/'planning.json').get('rack_adjustment_m'):
        raise ValueError(f'{directory}: missing revised cuRobo plan evidence')
    if proof['hard_recorded_motion_clearance']['minimum_m'] < .052:
        raise ValueError(f'{directory}: recorded motion clearance too small')
    for stage in ('slot_confirmed', 'slot_cleared', 'plated'):
        observed = [event['label'] for event in result['events'] if event['stage'] == stage]
        if len(observed) != 2 or set(observed) != TARGETS:
            raise ValueError(f'{directory}: both slices did not complete {stage}')
    validation = result['dataset_validation']
    frames = math.floor(row['motion_duration_s'] * 30 + 1e-8) + 1
    steps = round(row['motion_duration_s'] / result['physics_dt_s'])+1
    if (not validation['passed'] or validation['video_frames'] != dict.fromkeys(CAMERAS, frames)
            or validation['depth_rows'] != dict.fromkeys(CAMERAS, frames)
            or validation['physics_samples'] != steps
            or any(samples != steps for samples in validation['trajectory_rows'].values())
            or row['maximum_segment_excursion_rad'] > math.pi+.025):
        raise ValueError(f'{directory}: camera, depth, state or motion validation failed')
    for file, expected in row['sha256'].items():
        if sha256(directory/file) != expected:
            raise ValueError(f'{directory}: hash changed for {file}')
    return names, proof['hard_recorded_motion_clearance']['minimum_m'], quality['surrounding']


def verify(*, require_complete):
    rows = accepted_rows()
    plan = frozen_plan()
    counts = Counter(row['split'] for row in rows)
    complete = counts == {'train': 50, 'eval': 25}
    if require_complete and not complete:
        raise ValueError(f'Incomplete Hard collection: {dict(counts)}')
    heights = {row['tabletop_z_m'] for row in rows}
    if len(heights) > 1 or len({row['layout_sha256'] for row in rows}) != len(rows):
        raise ValueError('Hard scenes changed native table height or duplicated a task layout')
    splits = {}
    for split in ('train', 'eval'):
        subset = [row for row in rows if row['split'] == split]
        if not subset:
            continue
        verified = [check_episode(row, plan['slots'][row['slot']], plan['pool']['pools']) for row in subset]
        splits[split] = dict(episodes=len(subset), distinct_clutter=len(set().union(*(v[0] for v in verified))),
            clutter_counts=dict(Counter(row['count'] for row in subset)),
            median_visible_table_coverage=median(row['coverage'] for row in subset),
            minimum_motion_clearance_m=min(v[1] for v in verified),
            minimum_nearby_clutter=min(v[2]['nearby_count'] for v in verified),
            median_nearby_clutter=median(v[2]['nearby_count'] for v in verified),
            edge_arc_samples=sum(v[2].get('table_edge_arc', False) for v in verified),
            recentered_rack_samples=sum(row.get('rack_recentered', False) for row in subset))
    summary = dict(complete=complete, verified=len(rows), splits=splits, tabletop_heights_m=sorted(heights),
        palette=dict(Counter(row['table_palette'] for row in rows)),
        lighting=dict(Counter(row['lighting'] for row in rows)),
        max_replay_deviation_m=max((row['replay_deviation_m'] for row in rows), default=None),
        median_motion_duration_s=median(row['motion_duration_s'] for row in rows) if rows else None)
    save(REPORTS/('audit_final.json' if complete else 'audit_checkpoint.json'), summary)
    print(summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    verify(require_complete=not args.checkpoint)


if __name__ == '__main__':
    main()
