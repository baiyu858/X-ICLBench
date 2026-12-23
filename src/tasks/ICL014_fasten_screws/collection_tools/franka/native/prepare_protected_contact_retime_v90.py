"""Restore a full qualified grasp-to-release interval before scoped retiming."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import time
from prepare_scoped_retime_v77 import prepare
from retimed_qualification_validation import validate

B = Path(__file__).resolve().parents[1]


def protected_retime(rel, pair, revision, first_phase=None):
    progress = json.loads((B / 'reports/batch_progress.json').read_text())
    assert progress.get('active_source') != rel, 'Do not edit an active source plan'
    plan_path = B / 'inputs/franka' / rel / 'replay_plan.json'
    original = plan_path.read_bytes()
    plan = json.loads(original)
    baseline = Path(plan['baseline'])
    result = json.loads((baseline / 'result.json').read_text())
    assert result.get('accepted') and result.get('qualification_only')
    path = baseline / 'trajectory.jsonl'
    raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest() == plan['source_trace_sha256']
    trace = [json.loads(line) for line in raw.splitlines()]
    first = next(i for i, row in enumerate(trace) if row['phase'] == (first_phase or f'nut{pair}_grasp'))
    last = max(i for i, row in enumerate(trace) if row['phase'] == f'nut{pair}_release') + 1
    restored = [{'phase': row['phase'], 'source_frame': float(i), 'target': row['target']}
                for i, row in enumerate(trace[first:last], first)]
    frames = plan['frames_data']
    output = ([row for row in frames if row['source_frame'] < first] + restored +
              [row for row in frames if row['source_frame'] >= last])
    plan.update(frames_data=output, frames=len(output), duration_s=len(output) / 30)
    backup = B / 'reports/qualified_reference_revisions' / (revision + '_before_protection') / rel / 'replay_plan.json'
    backup.parent.mkdir(parents=True, exist_ok=True)
    assert not backup.exists()
    backup.write_bytes(original)
    assert hashlib.sha256(backup.read_bytes()).digest() == hashlib.sha256(original).digest()
    try:
        plan_path.write_text(json.dumps(plan, separators=(',', ':')))
        if len(output) > 2400:
            prepared = prepare(rel, revision=revision, protected_source_interval=(first, last))
        else:
            prepared = {'preparation': str(B / 'reports' / (rel.replace('/', '_') + '_retime_preparation_' + revision + '.json'))}
        final = json.loads(plan_path.read_text())
        actual = [row for row in final['frames_data'] if first <= row['source_frame'] < last]
        assert actual == restored, 'Protected interval must match every original qualified frame'
        proof = validate(final, json.loads((plan_path.parent / 'effective_scene.json').read_text()))
        report_path = Path(prepared['preparation'])
        report = json.loads(report_path.read_text()) if report_path.exists() else {'time': time.time(), 'source': rel}
        report.update(protected_source_interval=[first, last], protected_pair=pair,
                      full_grasp_to_release_frames_checked=len(restored),
                      complete_protected_contact_schedule_preserved=True,
                      original_before_protection=str(backup),
                      original_before_protection_sha256=hashlib.sha256(original).hexdigest(),
                      new_plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                      proof=proof, real_capture_and_independent_acceptance_required=True)
        report_path.write_text(json.dumps(report, indent=2))
        return {'source': rel, 'frames': final['frames'], 'protected_frames': len(restored), 'preparation': str(report_path)}
    except BaseException:
        plan_path.write_bytes(original)
        assert plan_path.read_bytes() == original
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--pair', type=int, choices=range(3), required=True)
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    print(json.dumps(protected_retime(args.source, args.pair, args.revision)))
