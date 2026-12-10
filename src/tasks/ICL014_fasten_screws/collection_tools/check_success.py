"""Independently validate the recorded T14 8 mm insertion contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import json
from pathlib import Path
from t14_tightening import VERSION, report_passed

def check(directory):
    result = _public_loads((directory / 'result.json').read_text())
    if result.get('success_contract_version') != VERSION:
        raise ValueError('Episode does not use the active 8 mm insertion contract')
    if result.get('environment') != 'official' or result.get('planner_backend') != 'curobo':
        raise ValueError('Episode is missing official environment/cuRobo provenance')
    checks = result.get('official_success_checks', {})
    for index in range(3):
        if not report_passed(result.get('tightening_reports', {}).get(f'nut{index}', {})):
            raise ValueError(f'Nut {index} measured 8 mm depth or safety checks failed')
        pair = checks.get(f'pair{index}', {})
        if not all((pair.get(key) is True for key in ('axis_up', 'xy_aligned', 'depth'))):
            raise ValueError(f'Official pair {index} checks did not all pass: {pair}')
    if checks.get('grippers_open') is not True or checks.get('robots_back_to_origin') is not True:
        raise ValueError('Official release or robot return condition failed')
    if result.get('success') is not True or result.get('failure_reasons'):
        raise ValueError('Active 8 mm insertion contract did not pass')
    source_layout = directory / 'source_layout.json'
    if not source_layout.is_file():
        raise ValueError('Missing source official saved layout')
    layout = _public_loads(source_layout.read_text())
    nuts = {item.get('label'): item for item in layout.get('Rigid', {}).get('factory_nut', [])}
    bolts = {item.get('label'): item for item in layout.get('Geometry', {}).get('factory_bolt', [])}
    for index in range(3):
        (nut, bolt) = (nuts.get(f'nut{index}'), bolts.get(f'bolt{index}'))
        if nut is None or bolt is None or nut.get('category_idx') != bolt.get('category_idx'):
            raise ValueError(f'Source layout is missing the official matching nut/bolt pair {index}')
    return {'success': True, 'score': result.get('score'), 'checks': checks, 'rotation_required': False, 'torque_required': False}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.episode_dir), indent=2))
if __name__ == '__main__':
    main()
