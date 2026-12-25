"""Check actual policy bindings and restoration before one physical trial."""
from pathlib import Path
import json, time, types
import numpy as np
import hotload

B = Path(__file__).resolve().parents[1]
m = hotload.load('prepare_v79', B / 'code/scoped_retained_feed_v79.py')
original_load = hotload.load
records = []
for filename in sorted({v[0] for v in m.SOURCES.values()}):
    policy = original_load('prepare_policy_' + filename, B / 'code' / filename)
    if filename == 'source_contract_depth_route_v40.py':
        owner, attr = policy, 'finish_pair'
    elif filename == 'registered_cumulative_hex_strategy_v36.py':
        owner, attr = policy.adaptive, '_hex_face_finish'
    else:
        owner, attr = policy.feedback.adaptive, '_hex_face_finish'
    actual_original = getattr(owner, attr)
    def unchanged(c, i, tool):
        return ('original', i)
    setattr(owner, attr, unchanged)
    for rel, (base, pair) in m.SOURCES.items():
        if base != filename:
            continue
        for raises in (False, True):
            old_integrated = m.feedback.helix._integrated_finish
            def fake_run(c, start_index=0):
                assert c.qualification_frame_cap == 3600
                fn = getattr(owner, attr)
                assert fn is not unchanged
                for j in range(3):
                    if j != pair:
                        assert fn(c, j, None) == ('original', j)
                if filename == 'source_contract_depth_route_v40.py':
                    changed = m.feedback.helix._integrated_finish
                else:
                    scope = dict(zip(fn.__code__.co_freevars, [v.cell_contents for v in fn.__closure__]))
                    changed = scope['measured']
                proxy = changed.__globals__['helix']
                assert proxy.helix_goal({'floor_z': .8, 'anchor_z': .83, 'angle': 0}, np.array([0, 0, .81]), .2)[2] < .81
                if raises:
                    raise ValueError('restore probe')
                return 'bound'
            policy.run = fake_run
            hotload.load = lambda name, path: policy if name.startswith('scoped_retained_base_v79_') else original_load(name, path)
            c = types.SimpleNamespace(effective={'delivery_relative': rel}, report={})
            try:
                try:
                    out = m.run(c)
                    assert not raises and out == 'bound'
                except ValueError:
                    assert raises
                assert getattr(owner, attr) is unchanged
                assert m.feedback.helix._integrated_finish is old_integrated
                assert not hasattr(c, 'qualification_frame_cap')
            finally:
                hotload.load = original_load
        records.append({'source': rel, 'base_policy': filename, 'pair': pair, 'changed_measured_feed_bound': True, 'unaffected_pair_binding_verified': True, 'normal_and_exception_restore_verified': True})
    setattr(owner, attr, actual_original)

diagnoses = {
    'clean/episode036': 'First180degree stroke lost entry to0.58mm then open reset toppled nut; fine feedback restores retained entry before reset',
    'clean/episode038': 'Regrasp after reverse reset grew XY1.29to4.42mm; cumulative physical hex reset and fine feedback replace reverse winding',
    'clean/episode041': 'Second84degree stroke tilted nut12.67degrees then reverse reset/regrasp grew XY4.85mm; fine feedback and physical hex reset',
    'clean/episode058': 'First140degree stroke lost entry1.46mm then opened and toppled; fine feedback restores entry before reset',
    'hard/episode072': 'Second169degree stroke grew XY7.51mm; fine measured feedback before drift',
}
(B / 'reports/scoped_retained_feed_preparation_v79.json').write_text(json.dumps({'time': time.time(), 'policy': 'scoped_retained_feed_v79.py', 'binding_checks': records, 'diagnoses': diagnoses, 'physical_validation_required': True}, indent=2))

m80 = original_load('prepare_v80', B / 'code/first_pair_measured_feed_v80.py')
original_builder = m80.base.fine.build_finish
def probe(c, start_index=0):
    fn = m80.base.fine.build_finish(m80.base.feedback)
    assert fn.__globals__['helix'].helix_goal({'floor_z': .8, 'anchor_z': .83, 'angle': 0}, np.array([0, 0, .81]), .2)[2] < .81
    if c.fail:
        raise ValueError('restore probe')
    return 'bound'
m80.base.run = probe
for fail in (False, True):
    c = types.SimpleNamespace(report={'source_layout_sha256': m80.base.LAYOUT}, fail=fail)
    try:
        assert m80.run(c) == 'bound' and not fail
    except ValueError:
        assert fail
    assert m80.base.fine.build_finish is original_builder
(B / 'reports/first_pair_measured_feed_preparation_v80.json').write_text(json.dumps({'time': time.time(), 'source': 'clean/episode032', 'prior_stalled_depth_m': .00709, 'prior_strokes': 13, 'changed_feed_binding_and_direction_verified': True, 'normal_and_exception_restore_verified': True, 'physical_validation_required': True}, indent=2))
print(json.dumps({'v79': len(records), 'v80': 'passed', 'restoration': 'normal_and_exception_passed'}))
