"""Shorten free robot motion on its qualified path; preserve contact schedules."""
from pathlib import Path
import gzip, hashlib, json, math, sys, time
import numpy as np
from retimed_qualification_validation import validate

B = Path(__file__).resolve().parents[1]

def prepare(rel, revision='v77', protected_source_interval=None, extra_free_waits=False,
            qualified_rotation_motion=False, entry_correction_waits=False):
    path = B / 'inputs/franka' / rel / 'replay_plan.json'
    raw = path.read_bytes()
    plan = json.loads(raw)
    source = Path(plan['baseline']) / 'trajectory.jsonl'
    trace_raw = source.read_bytes() if source.exists() else gzip.decompress(source.with_suffix('.jsonl.gz').read_bytes())
    trace = [json.loads(line) for line in trace_raw.splitlines()]
    target = np.asarray([row['target'] for row in trace])
    columns = np.r_[0:7, 9:16]
    limits = np.tile([2.175] * 4 + [2.61] * 3, 2)
    rows = plan['frames_data']
    output, changes = [], []
    needed = len(rows) - 2400
    assert needed > 0
    first = 0
    while first < len(rows):
        end = first + 1
        phase = rows[first]['phase']
        while end < len(rows) and rows[end]['phase'] == phase:
            end += 1
        segment = rows[first:end]
        contact = any(word in phase for word in ('tighten', 'ratchet', 'entry', 'thread', 'recenter', 'preorient'))
        if qualified_rotation_motion:
            assert rel == 'clean/episode043'
            if 'ratchet_reset' in phase or 'tighten' in phase:
                contact = False
        previous = rows[first - 1]['source_frame'] if first else rows[first]['source_frame']
        last = segment[-1]['source_frame']
        # Include every original integer knot so resampling stays on the
        # qualified polyline, even where the earlier plan skipped a corner.
        knots = np.unique(np.r_[previous, np.arange(math.floor(previous) + 1, math.ceil(last)), last])
        values = np.column_stack([np.interp(knots, np.arange(len(target)), target[:, k]) for k in range(18)])
        protected = protected_source_interval is not None and any(protected_source_interval[0] <= row['source_frame'] < protected_source_interval[1] for row in segment)
        free_motion = not protected and not contact and not phase.endswith(('settle', 'stable', 'grasp', 'release', 'open'))
        chosen = segment
        if needed and free_motion and len(knots) > 1:
            slew = np.max(np.abs(np.diff(values[:, columns], axis=0)) / limits, axis=1) * 30
            # Preserve the original timing of measured-seed command jumps
            # above nominal speed. Accelerate ordinary motion at most to
            # nominal Panda limits, and keep at least two samples per phase.
            durations = np.minimum(np.diff(knots), slew)
            durations = np.maximum(durations, 1e-9)
            clock = np.r_[0., np.cumsum(durations)]
            count = max(2, int(np.ceil(clock[-1])))
            count = max(count, len(segment) - needed)
            if count < len(segment):
                at = np.interp(np.linspace(0., clock[-1], count + 1)[1:], clock, knots)
                candidate = []
                for frame in at:
                    q = [float(np.interp(frame, np.arange(len(target)), target[:, k])) for k in range(18)]
                    candidate.append({'phase': phase, 'source_frame': float(frame), 'target': q})
                # Protect phase identity at the boundary and preserve exact
                # endpoints; the full independent proof also checks slew.
                if all(trace[math.ceil(row['source_frame'])]['phase'] == phase for row in candidate):
                    chosen = candidate
        removed = len(segment) - len(chosen)
        if removed:
            needed -= removed
            changes.append({'phase': phase, 'removed_motion_frames': removed})
        output.extend(chosen)
        first = end
    # Only constant, open-gripper initial/home/approach holds and supported
    # handoff waits are eligible. Never trim final stable or contact waits.
    categories = ('initial', 'home', 'handoff', 'approach')
    if extra_free_waits:
        categories += ('transfer', 'air', 'approach_remaining')
    if entry_correction_waits:
        assert rel == 'clean/episode043'
        categories += ('entry_correction', 'tracking', 'initial_remaining')
    for category in categories:
        result = []
        first = 0
        while first < len(output):
            end = first + 1
            phase = output[first]['phase']
            while end < len(output) and output[end]['phase'] == phase:
                end += 1
            eligible = (category == 'initial' and phase == 'initial_source_state') or (category == 'home' and phase.endswith('_home_settle')) or (category == 'handoff' and phase.endswith('_handoff_stable')) or (category == 'approach' and phase.endswith('_approach_settle'))
            if extra_free_waits:
                eligible = eligible or (category == 'transfer' and phase.endswith('_transfer_settle')) or (category == 'air' and phase.endswith(('_air_settle', '_air_center_settle'))) or (category == 'approach_remaining' and phase.endswith('_approach_settle'))
            if entry_correction_waits:
                eligible = eligible or (category == 'entry_correction' and phase.endswith('_entry_correction_settle')) or (category == 'tracking' and phase.endswith('_approach_tracking_feedback')) or (category == 'initial_remaining' and phase == 'initial_source_state')
            minimum = 3 if category == 'approach' else 2
            if category == 'approach_remaining':
                minimum = 1
            if category == 'initial_remaining':
                minimum = 1
            segment = output[first:end]
            constant = len({tuple(row['target']) for row in output[max(0, first - 1):end]}) == 1
            protected = protected_source_interval is not None and any(protected_source_interval[0] <= row['source_frame'] < protected_source_interval[1] for row in segment)
            count = min(needed, max(0, len(segment) - minimum)) if eligible and constant and not protected else 0
            if count:
                changes.append({'phase': phase, 'removed_constant_hold_frames': count})
                needed -= count
            result.extend(segment[count:])
            first = end
        output = result
    assert needed == 0, (rel, needed)
    plan['frames_data'] = output
    plan['frames'] = len(output)
    plan['duration_s'] = len(output) / 30
    proof = validate(plan, json.loads((path.parent / 'effective_scene.json').read_text()))
    backup = B / 'reports/qualified_reference_revisions' / revision / rel / 'replay_plan.json'
    backup.parent.mkdir(parents=True, exist_ok=True)
    assert not backup.exists()
    backup.write_bytes(raw)
    assert hashlib.sha256(backup.read_bytes()).digest() == hashlib.sha256(raw).digest()
    plan['scoped_free_motion_retime_' + revision] = {'changes': changes, 'contact_schedule_preserved_from_prior_plan': not (qualified_rotation_motion or entry_correction_waits), 'qualified_rotation_motion_to_nominal_envelope': qualified_rotation_motion, 'entry_correction_waits_shortened': entry_correction_waits, 'final60stable_preserved': True}
    path.write_text(json.dumps(plan, separators=(',', ':')))
    report = {'time': time.time(), 'source': rel, 'old_plan_sha256': hashlib.sha256(raw).hexdigest(), 'old_plan_preserved': str(backup), 'new_plan_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'changes': changes, 'proof': proof, 'real_capture_and_independent_acceptance_required': True}
    report_path = B / 'reports' / (rel.replace('/', '_') + '_retime_preparation_' + revision + '.json')
    report_path.write_text(json.dumps(report, indent=2))
    return {'source': rel, 'frames': plan['frames'], 'preparation': str(report_path), 'changes': len(changes)}

if __name__ == '__main__':
    print(json.dumps(prepare(sys.argv[1])))
