"""clean072: replay its first two pairs, then measure nut2 during rotation."""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np
import hotload
import ast

HERE = Path(__file__).resolve().parent


def build_route(original, pickup_offset_m, entry_depth_m):
    """Change only the named grasp and entry expressions, before any patching."""
    tree = ast.parse(Path(original.__code__.co_filename).read_text())
    function, = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == original.__name__]
    counts = {'hand_goal': 0, 'entry_root_z': 0}
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign):
            continue
        names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        for name, before, after in (('hand_goal', .002, pickup_offset_m),
                                     ('entry_root_z', .0035, entry_depth_m)):
            if name in names:
                for value in ast.walk(node.value):
                    if isinstance(value, ast.Constant) and type(value.value) is float and value.value == before:
                        value.value = after
                        counts[name] += 1
    assert counts == {'hand_goal': 1, 'entry_root_z': 1}, counts
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]),
                 original.__code__.co_filename, 'exec'), original.__globals__, scope)
    return scope[original.__name__]


def prefix(task, effective, reference_plan=None):
    task = Path(task)
    plan = json.loads((Path(reference_plan) if reference_plan is not None else
                       task / 'inputs/franka/clean/episode072/replay_plan.json').read_text())
    baseline = Path(plan['baseline'])
    result = json.loads((baseline / 'result.json').read_text())
    source = json.loads((baseline / 'effective_scene.json').read_text())
    identity = hotload.load('third_live_identity_v102', HERE / 'layout_identity.py')
    assert identity.adjustments_valid(effective) and identity.layout_sha256(source) == identity.layout_sha256(effective)
    assert result['accepted'] and result['frames'] == 2197
    path = baseline / 'trajectory.jsonl'
    raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest() == plan['source_trace_sha256']
    trace = [json.loads(line) for line in raw.splitlines()]
    end = next(i for i, row in enumerate(trace) if row['phase'].startswith('nut2_'))
    assert end == 1417 and trace[end - 1]['phase'] == 'nut1_home_settle'
    return trace[:end], {'qualification': str(baseline), 'trace_sha256': plan['source_trace_sha256'],
                         'qualified_prefix_frames': end, 'all_prefix_targets_and_timing_preserved': True}


def run(c, start_index=0, reference_plan=None, pickup_offset_m=.002, entry_depth_m=.0035):
    assert start_index == 0 and c.effective['delivery_relative'] == 'clean/episode072'
    rows, evidence = prefix(c.TASK, c.effective, reference_plan)
    c.report['third_live_feedback_v102'] = {
        **evidence, 'changed_pair': 2, 'maximum_feedback_angle_deg': 15,
        'prior_formal_release_xy_m': .005562081933021545,
        'prior_formal_release_axis_deg': 22.371519198599422,
        'source_layout_audited_bolt0_shift_native_collision_checks_and_final_contract_unchanged': True,
        'formal_frame_cap': 2400, 'maximum_causal_attempts': 1,
    }
    for row in rows:
        target = np.asarray(row['target'])
        for offset, side in ((0, 'left'), (9, 'right')):
            assert target[offset + 7] == target[offset + 8]
            c.targets[side] = target[offset:offset + 7].copy()
            c.grips[side] = float(target[offset + 7])
        c.tick(row['phase'])
    for i in range(2):
        metric = c.metric(i)
        if metric['depth_m'] < .008 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
            raise RuntimeError('Released pair failed live feedback prefix: ' + str(metric))
        c.report.setdefault('released_pairs', []).append(metric)
    return run_final_pair(c, pickup_offset_m, entry_depth_m)


def run_final_pair(c, pickup_offset_m=.002, entry_depth_m=.0035):
    assert c.effective['delivery_relative'] == 'clean/episode072'
    policy = hotload.load('third_live_route_base_v102', HERE / 'registered_causal_recovery_v44.py')
    feedback = policy.feedback
    fine = hotload.load('third_live_fine_v102', HERE / 'scoped_fine_contact_feedback_v54.py')
    feed = hotload.load('third_live_feed_v102', HERE / 'second_pair_measured_feed_v75.py')
    adaptive = feedback.adaptive
    original = adaptive._hex_face_finish
    measured = feed.build_finish(fine.build_finish, feedback)

    def finish(control, i, tool):
        assert i == 2
        return measured(control, i, tool)

    assert pickup_offset_m in (.002, -.002) and entry_depth_m in (.0035, .006)
    pickup = policy.continuation.base
    original_route = pickup._run_source_route
    sentinel = object()
    previous_entry = c.__dict__.get('entry_depth_override_m', sentinel)
    changed = pickup_offset_m != .002 or entry_depth_m != .0035
    route = build_route(original_route, pickup_offset_m, entry_depth_m) if changed else original_route
    try:
        adaptive._hex_face_finish = finish
        pickup._run_source_route = route
        if changed:
            c.entry_depth_override_m = {2: entry_depth_m}
        return policy.run(c, start_index=2)
    finally:
        adaptive._hex_face_finish = original
        pickup._run_source_route = original_route
        if previous_entry is sentinel:
            c.__dict__.pop('entry_depth_override_m', None)
        else:
            c.entry_depth_override_m = previous_entry
