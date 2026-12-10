"""Exercise the final episode and independent checker at the 8 mm boundary."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

TASK = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TASK.parents if (p / 'src/collection_pipeline').is_dir())
sys.path[:0] = [str(ROOT / 'src'), str(TASK / 'collection_tools')]
from collection_pipeline.resource_paths import configure
configure(TASK.name)
from t14_official_expert import Episode
from t14_tightening import TighteningMonitor, VERSION
from check_success import check


@pytest.mark.parametrize('last_depth,expected', [(.007999, False), (.008, True), (.0082, True)])
def test_final_episode_uses_eight_mm_for_every_pair_and_keeps_native_reward_as_reference(tmp_path, last_depth, expected):
    # No simulator or new trajectories: exercise the actual final acceptance
    # logic after three completed routes with measured final pair states.
    episode = Episode.__new__(Episode)
    episode.physics_dt = 1.
    episode.args = SimpleNamespace(record_video=False)
    episode.step_count = episode.frame_count = 0
    episode.sample = lambda: None
    episode.step = lambda: None
    episode.move_nut = lambda _: iter(())
    episode.park = lambda: iter(())
    episode.execute = lambda route: list(route)
    depths = {'nut0': .008, 'nut1': .0081, 'nut2': last_depth}
    episode.pair_metrics = lambda nut, bolt: {
        'depth_m': depths[nut], 'passed': depths[nut] >= .008}
    reward = SimpleNamespace(
        step=lambda: None, get_reward=lambda: np.array([False]),
        call_func_parser=lambda value, _: value,
        is_axis_up=lambda **_: True,
        is_AB_xy_distance_within_threshold=lambda **_: True,
        is_all_gripper_open=lambda **_: True,
        all_robot_back_to_origin=lambda: True)
    episode.native_env = SimpleNamespace(run_reward=lambda: None, reward_manager=reward)
    reports = {}
    for i in range(3):
        monitor = TighteningMonitor(None, None, {'depth_m': .0081})
        reports[f'nut{i}'] = dict(monitor.report, passed=True, measured_turns=1.6)
    episode.result = {
        'failure_reasons': [], 'tightening_reports': reports,
        'success_contract_version': VERSION, 'environment': 'official',
        'planner_backend': 'curobo'}
    episode.run()
    result = episode.result
    assert result['success'] is expected
    assert result['official_reward'] == [False]
    assert result['official_reward_is_reference_only'] is True
    assert result['official_success_checks']['pair2']['depth_m'] == last_depth
    (tmp_path / 'result.json').write_text(json.dumps(result))
    layout = {
        kind: {asset: [{'label': f'{label}{i}', 'category_idx': i} for i in range(3)]}
        for kind, asset, label in [('Rigid', 'factory_nut', 'nut'), ('Geometry', 'factory_bolt', 'bolt')]}
    (tmp_path / 'source_layout.json').write_text(json.dumps(layout))
    if expected:
        assert check(tmp_path)['success'] is True
        assert check(tmp_path)['rotation_required'] is False
    else:
        with pytest.raises(ValueError):
            check(tmp_path)
