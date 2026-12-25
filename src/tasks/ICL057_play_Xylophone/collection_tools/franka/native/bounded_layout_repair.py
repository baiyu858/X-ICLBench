"""Stage-aware, ten-attempt XY repairs; the immutable source plan stays intact."""
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time

VERSION = 'stage_xy_ten_20261117_v1'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def objects(row):
    return {o['label']: o for section in ('Rigid', 'Geometry', 'Articulation')
            for group in row['layout'].get(section, {}).values() for o in group
            if o.get('label')}


def policy(root):
    return read(Path(root) / 'control/bounded_repair/policy.json')


def attempts(jobs, case):
    return [j for j in jobs if j.get('episode_id') == case
            and j.get('layout_repair', {}).get('version') == VERSION]


def candidates(root, values, jobs):
    p = policy(root)
    if not p.get('enabled'):
        return values
    counts = {}
    for j in jobs:
        if j.get('layout_repair', {}).get('version') == VERSION:
            i = j.get('episode_id')
            counts[i] = counts.get(i, 0) + 1
    return [i for i in values if counts.get(i, 0) < p['max_attempts']]


def latest_failure(root, case, jobs):
    diagnostics = [j['failure'] for j in jobs if j.get('episode_id') == case
                   and j.get('state') == 'failed' and j.get('failure')]
    for path in (Path(root) / 'control').glob('failure_index_*.jsonl'):
        for line in path.read_text().splitlines():
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if value.get('episode_id') == case:
                diagnostics.append(value)
    return max(diagnostics, key=lambda d: d.get('at', 0)) if diagnostics else {}


def select_labels(task, phase, reason, row):
    names = objects(row)
    text = (phase + ' ' + reason).lower()
    if not phase and any(s in text for s in ('native exit', 'deadline', 'camera payload', 'filenotfound', 'attributeerror')):
        return 'infrastructure_retry', []
    if task == '020':
        return 'target', sorted(n for n in names if n.startswith('button'))
    grasp = any(s in text for s in ('grasp', 'physical lift', 'lift_target', 'lift_digit', 'lift_mallet',
                                  'approach_target', 'approach_digit', 'approach_mallet'))
    grasp = grasp or bool(re.search(r'bottle\d+_(?:approach|grasp|lift)', text))
    if 'lift_after_' in text:
        grasp = False
    if task == '035':
        return ('initial', re.findall(r'target\d+', text)[:1] or ['target0']) if grasp else ('target', ['pen_holder'])
    if task == '050':
        return ('initial', re.findall(r'digit_\d+', text)[:1] or sorted(n for n in names if n.startswith('digit_'))) if grasp else ('target', sorted(n for n in names if n.startswith('mat_')))
    if task == '057':
        if grasp:
            return 'initial', ['mallet']
        if any(s in text for s in ('carry_mallet', 'place_mallet', 'release_mallet', 'retreat_mallet', 'tabletop mallet release')):
            return 'final_release', ['mallet_release']
        return 'target', ['xylophone']
    if task == '060':
        return ('initial', re.findall(r'bottle\d+', text)[:1] or sorted(n for n in names if n.startswith('bottle'))) if grasp else ('target', ['dustbin'])
    raise ValueError('Unregistered repair task ' + task)


def successful_rows(root, plan):
    root = Path(root)
    output = []
    for row in plan['rows']:
        ep = root / 'data' / row['split'] / ('episode%03d' % row['episode_id'])
        receipt = read(ep.parent / ('.' + ep.name + '.migrated.json'))
        if (receipt.get('verified') and receipt.get('source_deleted')
                or read(ep / 'publication_ready.json').get('accepted')):
            output.append(row)
    return output


def safe_positions(base, changed):
    old, new = objects(base), objects(changed)
    for label in old:
        a, z = old[label], new[label]
        if math.dist(a['default_pos'][:2], z['default_pos'][:2]) > .02000001:
            return False
        if a['default_pos'] != z['default_pos'] and not (abs(z['default_pos'][0]) < .65 and -.60 < z['default_pos'][1] < .45):
            return False
    labels = [n for n in old if n != 'camera_stand']
    for i, a in enumerate(labels):
        for z in labels[i + 1:]:
            before = math.dist(old[a]['default_pos'][:2], old[z]['default_pos'][:2])
            after = math.dist(new[a]['default_pos'][:2], new[z]['default_pos'][:2])
            if after < min(before, .035) - .001:
                return False
    return True


def apply(row, spec):
    if spec is None:
        return copy.deepcopy(row)
    assert spec['version'] == VERSION and digest(row) == spec['baseline_row_sha256']
    changed = copy.deepcopy(row)
    old, new = objects(row), objects(changed)
    for label, delta in spec.get('xy_offsets', {}).items():
        assert label in old and label in row['assets'] and len(delta) == 2
        assert all(math.isfinite(v) for v in delta) and math.hypot(*delta) <= .02000001
        obj = new[label]
        obj['default_pos'][:2] = [old[label]['default_pos'][i] + delta[i] for i in (0, 1)]
        for i, key in enumerate(('xlim', 'ylim')):
            if key in obj:
                obj[key] = [obj['default_pos'][i]] * 2
    for name, delta in spec.get('final_offsets', {}).items():
        assert name == 'mallet_release' and len(delta) == 2 and math.hypot(*delta) <= .02000001
    assert changed['assets'] == row['assets'] and changed['asset_sha256'] == row['asset_sha256']
    assert safe_positions(row, changed), 'Repair introduces an unsafe position change'
    changed['_bounded_repair'] = copy.deepcopy(spec)
    return changed


def prepare(root, case, jobs):
    root = Path(root)
    p = policy(root)
    if not p.get('enabled'):
        return None
    previous = [j for j in jobs if j.get('episode_id') == case]
    if not any(j.get('state') == 'failed' for j in previous):
        return None
    tagged = attempts(previous, case)
    if len(tagged) >= p['max_attempts']:
        return False
    plan = read(root / 'plan.json')
    row = next(r for r in plan['rows'] if r.get('case_id', r['episode_id']) == case)
    failure = latest_failure(root, case, previous)
    phase, reason = failure.get('phase') or '', failure.get('reason') or ''
    task = plan['task'][3:6]
    role, labels = select_labels(task, phase, reason, row)
    index = len(tagged)
    older = max(tagged, key=lambda j: j.get('created', 0))['layout_repair'] if tagged else {}
    spec = dict(version=VERSION, attempt=index + 1, max_attempts=p['max_attempts'],
                case=case, role=role, labels=labels, failure_phase=phase,
                failure_reason=reason[:250], baseline_row_sha256=digest(row),
                xy_offsets=copy.deepcopy(older.get('xy_offsets', {})),
                final_offsets=copy.deepcopy(older.get('final_offsets', {})))
    original = objects(row)
    angle = int(hashlib.sha256((task + ':' + str(case)).encode()).hexdigest()[:8], 16) / 2**32 * math.tau
    templates = successful_rows(root, plan)
    if labels and labels[0] in original:
        label = labels[0]
        compatible = [r for r in templates if r.get('assets', {}).get(label) == row['assets'].get(label)]
        if compatible:
            closest = min(compatible, key=lambda r: math.dist(objects(r)[label]['default_pos'][:2], original[label]['default_pos'][:2]))
            target, source = objects(closest)[label]['default_pos'], original[label]['default_pos']
            if math.dist(target[:2], source[:2]) > 1e-6:
                angle = math.atan2(target[1] - source[1], target[0] - source[0])
                spec['guide_case'] = closest.get('case_id', closest['episode_id'])
    radius = .004 + index * .0017
    for alternate in range(16):
        theta = angle + index * 2.399963229728653 + alternate * math.tau / 16
        delta = [round(radius * math.cos(theta), 8), round(radius * math.sin(theta), 8)]
        candidate = copy.deepcopy(spec)
        if role == 'final_release':
            candidate['final_offsets']['mallet_release'] = delta
        else:
            for label in labels:
                candidate['xy_offsets'][label] = delta
        try:
            apply(row, candidate)
        except AssertionError:
            continue
        return candidate
    raise RuntimeError('No safe bounded XY candidate for case %s' % case)


def final_offset(row, label):
    delta = row.get('_bounded_repair', {}).get('final_offsets', {}).get(label, [0., 0.])
    return [delta[0], delta[1], 0.]


def verify_release(root):
    root = Path(root)
    release = read(root / 'control/bounded_repair/release.json')
    assert hashlib.sha256((root / 'plan.json').read_bytes()).hexdigest() == release['plan_sha256']
    code = root / release['code_directory']
    for name, expected in release['code_sha256'].items():
        assert hashlib.sha256((code / name).read_bytes()).hexdigest() == expected, name
    return code


def exhausted_summary(root, values, jobs):
    """A terminal result is exhaustion, never a fabricated collection success."""
    p = policy(root)
    if not p.get('enabled'):
        return
    stopped = [i for i in values if len(attempts(jobs, i)) >= p['max_attempts']]
    for case in stopped:
        receipt = read(Path(root) / 'control/bounded_repair/exhausted' / ('episode_%03d.json' % case))
        if not receipt or receipt.get('protected_or_pending'):
            cleanup_exhausted(root, case, jobs)
    busy = any(j.get('episode_id') in values and j.get('state') in ('prepared', 'running', 'validating') for j in jobs)
    if values and len(stopped) == len(values) and not busy:
        atomic(Path(root) / 'control/bounded_repair/terminal.json',
               dict(status='budget_exhausted', cases=stopped, at=time.time()))


def cleanup_exhausted(root, case, jobs, lease_held=False):
    """Delete only explicit failed payloads after ten terminal repairs, under the episode lock."""
    root = Path(root).resolve()
    tagged = attempts(jobs, case)
    if len(tagged) < policy(root).get('max_attempts', 10) or any(j.get('state') in ('prepared', 'running', 'validating') for j in tagged):
        return
    import fcntl
    handle = None
    try:
        if not lease_held:
            handle = (root / 'leases' / ('episode_%03d.lock' % case)).open('a')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
        from failure_retention import writers, is_open
        opened = writers()
        deleted, protected = [], []
        for old in jobs:
            if old.get('episode_id') != case or old.get('state') != 'failed':
                continue
            out = Path(old['output'])
            assert out.parent == root / 'attempts' and re.fullmatch(r'episode_\d{3}_try\d+_seeta-(?:[12]gpu|38084)_[0-9a-f]{8}', out.name)
            if out.is_symlink() or not out.exists():
                continue
            ready = read(out / 'writers_closed.json')
            if (not ready.get('all_managed_writers_closed') and old.get('failure_retention') != 'head_video_only') or is_open(out, opened):
                protected.append(old['id'])
                continue
            result = read(out / 'result.json')
            if result.get('accepted') or result.get('robot_task_success') and result.get('independent_task_success') or read(out / 'publication_ready.json').get('accepted'):
                protected.append(old['id'])
                continue
            shutil.rmtree(out)
            log = root / 'logs' / (old['id'] + '.log')
            if log.is_file() and not is_open(log, opened):
                log.unlink()
            deleted.append(old['id'])
        atomic(root / 'control/bounded_repair/exhausted' / ('episode_%03d.json' % case),
               dict(case=case, status='exhausted', attempts=len(tagged), max_attempts=10,
                    deleted_failed_payloads=deleted, protected_or_pending=protected, at=time.time()))
    finally:
        if handle is not None:
            handle.close()
