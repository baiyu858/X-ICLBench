"""Authorized serial 150-source closure with one reusable resident and recovery records."""
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from gpu_accounting import valid_pid
from sample_admission import C, P, T, allocated, gate, save

R = T/'runtime'
BASE = '/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer'
STARTED = time.time()
LOCK = None
CONTROLLER = None
OWNER = None


def read(p, fallback=None):
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback if fallback is not None else {}


def assert_owner():
    assert read(C/'claims/ICL005/owner.json')['claim_id'] == OWNER['claim_id'], 'Task ownership changed'


def state_path(row):
    return T/'reports/full_batch_sources'/(row['source_episode']+'.json')


def mapping():
    return read(T/'reports/source_output_mapping.json')


def update_row(row, **kw):
    d = mapping()
    target = next(r for r in d['rows'] if r['source_episode'] == row['source_episode'])
    target.update(**kw)
    save(T/'reports/source_output_mapping.json', d)
    row.update(**kw)


def phase(name, row=None, **kw):
    assert_owner()
    d = dict(phase=name, controller=CONTROLLER, updated=time.time(),
             current_source=row['source_episode'] if row else None, **kw)
    save(R/'full_batch_status.json', d)
    rows = mapping()['rows']
    verified = [r for r in rows if r.get('status') in ('remote_verified', 'existing_fully_verified')]
    progress = dict(task='ICL005', completed=False, total_sources=150, phase=name,
                    current_source=d['current_source'], qualified_sources=len(verified),
                    qualified_clean=sum(r['source_episode'].startswith('clean/') for r in verified),
                    qualified_hard=sum(r['source_episode'].startswith('hard/') for r in verified),
                    remaining_sources=150-len(verified),
                    needs_analysis=sum(r.get('status')=='needs_analysis' for r in rows),
                    controller=CONTROLLER, worker=worker(),
                    sample_user_accepted=True, automatic_capture_allowed=True,
                    updated=time.time())
    save(T/'reports/batch_progress.json', progress)
    print(json.dumps(d, ensure_ascii=False), flush=True)


def reconcile_existing_audits():
    d = mapping()
    changed = False
    for row in d['rows']:
        if row['action'] != 'audit_existing_candidate':
            continue
        report_path = T/'reports/existing_full_audits'/(row['source_episode']+'.json')
        report = read(report_path)
        if not report:
            continue
        if report.get('passed') and report.get('local_media_cleaned'):
            row.update(status='existing_fully_verified', action='reuse_existing', full_audit=str(report_path))
        else:
            row.update(action='collect_missing', status='pending',
                       delivery_namespace='source_matched_reproduction_v1', existing_path=None,
                       collection_reason='historical_full_audit_failed_distinct_reproduction',
                       failed_full_audit=str(report_path))
        changed = True
    if changed:
        save(T/'reports/source_output_mapping.json', d)


def worker():
    w = read(R/'worker.json')
    return w if valid_pid(w, T) is not None else {}


def stop_requested():
    s = read(R/'user_stop.json')
    return bool(s and not s.get('automatic_restart_allowed', False) and
                s.get('requested_unix', 0) > read(T/'reports/full_batch_authorization.json')['authorized_unix'])


def wait_admission(row):
    while True:
        assert_owner()
        if stop_requested():
            phase('user_requested_resource_wait', row)
            time.sleep(30)
            continue
        proof = gate(renew=True)
        if proof['passed']:
            return proof
        phase('resource_wait', row, gate=proof)
        time.sleep(30)


def ensure_worker(row):
    w = worker()
    if w:
        assert w['state'] != 'poisoned', 'Poisoned resident requires diagnosed rebuild'
        return w
    wait_admission(row)
    phase('resident_rebuilding_after_confirmed_exit', row, previous=read(R/'worker.json'))
    with (T/'logs/resident.log').open('a') as log:
        child = subprocess.Popen(['bash', str(T/'code/start.sh')], stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 env=dict(os.environ, ICL005_GPU='0'))
    ticks = Path(f'/proc/{child.pid}/stat').read_text().split()[21]
    with (C/'resources/admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert_owner()
        d = read(T/'reports/resource_reservation.json')
        d.update(status='active', worker_pid=child.pid,
                 processes=[dict(pid=child.pid, start_ticks=ticks)], updated_unix=time.time())
        save(C/'resources/reservations'/(d['reservation_id']+'.json'), d)
        save(T/'reports/resource_reservation.json', d)
    deadline = time.time()+300
    while child.poll() is None and time.time() < deadline:
        w = worker()
        if w.get('pid') == child.pid and w.get('state') == 'ready':
            return w
        time.sleep(5)
    raise RuntimeError('Resident launch did not become ready; preserve launch diagnostics')


def target_exists(row):
    from nas_read import NASRead
    namespace = row.get('delivery_namespace')
    root = BASE+('/'+namespace if namespace else '')
    split, name = row['output_episode'].split('/')
    with NASRead('/') as nas:
        if namespace and not any(e['name'] == namespace for e in nas.list(BASE, 1000)['entries']):
            return False
        if not any(e['name'] == split for e in nas.list(root, 1000)['entries']):
            return False
        return any(e['name'] == name for e in nas.list(root+'/'+split, 1000)['entries'])


def verify_current_source(row):
    from nas_read import NASRead
    from refresh_inventory import clock
    evidence = []
    with NASRead('/') as nas:
        ls = nas.list(row['source_path'], 1000)
        files = {e['name']: e for e in ls['entries'] if not e.get('directory')}
        names = ['official_layout.json', 'result.json']
        if row['source_episode'].startswith('hard/'):
            names += ['hard_scene.json', 'distractor_catalog.json']
        for name in names:
            path = T/'source/x5'/row['source_episode']/name
            local = hashlib.sha256(path.read_bytes()).hexdigest()
            data = nas.read_bytes(row['source_path']+'/'+name, 4*2**20)
            remote = hashlib.sha256(data).hexdigest()
            assert local == remote, 'Current source changed: '+row['source_episode']+'/'+name
            evidence.append(dict(name=name, sha256=remote, bytes=len(data)))
        measured = clock(nas, row['source_video']['path'], files['video.mp4']['size'])
    assert measured['moov_sha256'] == row['source_video']['moov_sha256']
    assert measured['duration_s'] == row['source_video']['duration_s']
    save(T/'reports/source_checks'/(row['source_episode']+'.json'),
         dict(passed=True, source=row['source_episode'], files=evidence,
              source_video=measured, limit_s=row['franka_limit_s'], checked_unix=time.time()))


def monitor_collection(row, s):
    w = worker()
    assert w and str(w['pid']) == str(s['worker']['pid'])
    peak = read(T/'reports'/('resource_peak_'+s['attempt']+'.json'),
                dict(attempt=s['attempt'], observations=0, gpu_peak_observed_mib=0, pool_peak_observed_bytes=0))
    paused = False
    while True:
        receipt = read(R/'receipt.json')
        live = worker()
        if receipt.get('request_id') == s['request']['request_id'] and live.get('state') in ('ready', 'poisoned'):
            if paused:
                os.killpg(w['pid'], signal.SIGCONT)
            save(T/'reports/attempts'/s['attempt']/'collection_receipt.json', receipt)
            return receipt
        assert live and live['pid'] == w['pid'], 'Resident exited during capture'
        assert live.get('state') != 'poisoned', 'GPU context poisoned during capture'
        proof = gate(renew=True)
        peak.update(observations=peak['observations']+1,
                    gpu_peak_observed_mib=max(peak['gpu_peak_observed_mib'], proof['gpu_actual_mib']),
                    pool_peak_observed_bytes=max(peak['pool_peak_observed_bytes'], proof['own_pool_allocated_bytes']),
                    updated_unix=time.time())
        save(T/'reports'/('resource_peak_'+s['attempt']+'.json'), peak)
        if not proof['passed'] or stop_requested():
            if not paused:
                os.killpg(w['pid'], signal.SIGSTOP)
                paused = True
            phase('active_capture_resource_paused', row, gate=proof, attempt=s['attempt'])
            time.sleep(30)
            continue
        if paused:
            os.killpg(w['pid'], signal.SIGCONT)
            paused = False
            phase('collecting', row, attempt=s['attempt'], resumed=True)
        time.sleep(5)


def subprocess_stage(row, s, script, stage):
    phase(stage, row, attempt=s['attempt'])
    command = ['bash', '-c', 'source "$1"; exec "$ROBODOJO_PYTHON" "$2" "$3" "$4"',
               'ICL005', str(R/'activate.sh'), str(T/'code'/script),
               str(P/'attempts'/s['attempt']), row['source_episode']]
    logfile = T/'logs'/(stage+'_'+s['attempt']+'.log')
    with logfile.open('a') as log:
        p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    began = time.time()
    while p.poll() is None:
        assert_owner()
        if time.time()-began > 1800:
            phase('long_post_collection_stage', row, stage=stage, attempt=s['attempt'], pid=p.pid)
        time.sleep(5)
    assert p.returncode == 0, stage+' failed; see '+str(logfile)


def next_attempt(row):
    prefix = row['output_episode'].split('/')[0]+f"_{row['source_number']:03d}_full"
    for n in range(100):
        name = prefix+f'{n:02d}'
        if not (P/'attempts'/name).exists() and not (T/'reports/attempts'/name).exists():
            return name
    raise RuntimeError('Attempt limit reached; diagnosis required')


def collect_one(row):
    s = read(state_path(row))
    if s.get('phase') == 'needs_analysis':
        key = s.get('attempt', row['source_episode'].replace('/', '_')+'_predispatch')
        auth = read(T/'runtime/retry_authorizations'/(key+'.json'))
        if not all(auth.get(k) for k in ('diagnosis', 'change', 'verification_target')):
            return
        save(T/'reports/applied_repairs'/(key+'.json'), auth)
        if auth.get('revalidate_same_candidate'):
            s.update(phase='validating')
            save(state_path(row),s)
        else:
            s = {}
    if not s:
        wait_admission(row)
        phase('checking_current_source_and_target', row)
        while True:
            try:
                verify_current_source(row)
                if target_exists(row):
                    raise AssertionError('Destination appeared without our verified receipt; audit it, never overwrite')
                break
            except (ConnectionError, OSError) as exc:
                phase('source_network_wait', row, error=repr(exc))
                time.sleep(30)
        w = ensure_worker(row)
        assert w['state'] == 'ready', 'Another request is active; recover it first'
        attempt = next_attempt(row)
        job = dict(op='collect', case=row['output_episode'].split('/')[0]+f":{row['source_number']:03d}",
                   attempt=attempt, token=w['token'], request_id=uuid.uuid4().hex)
        s = dict(phase='collecting', source=row['source_episode'], attempt=attempt,
                 worker=w, request=job, started=time.time())
        # Durable intent precedes the single atomic request; recovery uses its ID.
        save(state_path(row), s)
        assert not (R/'request.json').exists(), 'Pending request preserved'
        update_row(row, status='collecting', current_attempt=attempt)
        save(R/'request.json', job)
        phase('collecting', row, attempt=attempt, worker_pid=w['pid'], request_id=job['request_id'])
    attempt = P/'attempts'/s['attempt']
    if s['phase'] == 'collecting':
        receipt = read(R/'receipt.json')
        if receipt.get('request_id') != s['request']['request_id']:
            receipt = monitor_collection(row, s)
        else:
            live = worker()
            assert live.get('state') == 'ready', 'Capture finalization is still active'
            save(T/'reports/attempts'/s['attempt']/'collection_receipt.json', receipt)
        result = read(attempt/'result.json')
        assert receipt.get('status') == 'ok' and result.get('accepted') and result.get('status') == 'completed', json.dumps(dict(receipt=receipt, error=result.get('error'), finalization_error=result.get('finalization_error')), ensure_ascii=False)
        assert result.get('resident_pid') == receipt['pid']
        s.update(phase='validating', collected_unix=time.time())
        save(state_path(row), s)
    if s['phase'] == 'validating':
        subprocess_stage(row, s, 'validate_independent.py', 'validating')
        subprocess_stage(row, s, 'validate_public_storage.py', 'validating_public_storage')
        s.update(phase='publishing', validated_unix=time.time())
        save(state_path(row), s)
    if s['phase'] == 'publishing':
        # Transient NAS/transfer errors retry the SAME validated candidate only.
        while True:
            try:
                recpath = T/'reports/nas_uploads'/(row['output_episode'].replace('/', '_')+'.json')
                existing_receipt = read(recpath)
                if existing_receipt.get('status') == 'remote_verified' and existing_receipt.get('source_episode') == row['source_episode']:
                    if not existing_receipt.get('cleanup_complete'):
                        from publish_one import cleanup_verified
                        cleanup_verified(existing_receipt['local_attempt'], existing_receipt, recpath)
                    break
                subprocess_stage(row, s, 'publish_one.py', 'publishing')
                break
            except Exception as exc:
                phase('waiting_publication_retry', row, attempt=s['attempt'], error=repr(exc))
                time.sleep(30)
        recpath = T/'reports/nas_uploads'/(row['output_episode'].replace('/', '_')+'.json')
        rec = read(recpath)
        assert rec['status'] == 'remote_verified' and rec['cleanup_complete']
        s.update(phase='remote_verified', receipt=str(recpath), completed_unix=time.time())
        save(state_path(row), s)
        update_row(row, status='remote_verified', publication_receipt=str(recpath),
                   existing_path=rec['proof']['destination'], action='reuse_verified_current_run')
        phase('delivered_verified_and_cleaned', row, attempt=s['attempt'], destination=rec['proof']['destination'])


def reconcile_receipts():
    d = mapping()
    for row in d['rows']:
        recpath = T/'reports/nas_uploads'/(row['output_episode'].replace('/', '_')+'.json')
        r = read(recpath)
        if r.get('status') == 'remote_verified' and r.get('source_episode') == row['source_episode']:
            if not r.get('cleanup_complete'):
                from publish_one import cleanup_verified
                cleanup_verified(r['local_attempt'], r, recpath)
            row.update(status='remote_verified', action='reuse_verified_current_run',
                       existing_path=r['proof']['destination'], publication_receipt=str(recpath))
    save(T/'reports/source_output_mapping.json', d)


def main():
    global LOCK, OWNER, CONTROLLER
    LOCK = (R/'controller.lock').open('a')
    fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert read(T/'reports/full_batch_authorization.json')['accepted']
    assert read(T/'configs/execution_policy.json')['sample_accepted']
    CONTROLLER = dict(pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
                      started=STARTED, scope='all_150_sources', code=str(Path(__file__).resolve()))
    OWNER = read(T/'reports/owner.json')
    with (C/'maintenance.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert_owner()
        OWNER.update(status='full_batch_supervised', pid=os.getpid(), controller_pid=os.getpid(),
                     start_ticks=CONTROLLER['start_ticks'], automatic_capture_allowed=True,
                     automatic_restart_allowed=True, updated_unix=time.time())
        save(T/'reports/owner.json', OWNER)
        save(C/'claims/ICL005/owner.json', OWNER)
    save(R/'controller.json', CONTROLLER)
    reconcile_receipts()
    while True:
        reconcile_existing_audits()
        rows = mapping()['rows']
        pending = [r for r in rows if r['action'] == 'collect_missing' and r['status'] != 'remote_verified']
        # Missing destinations first, then distinct reproduction versions.
        priorities=read(R/'full_batch_priorities.json', {}).get('sources', [])
        def order(r):
            s=read(state_path(r))
            active=s.get('phase') in ('collecting','validating','publishing')
            return (not active, priorities.index(r['source_episode']) if r['source_episode'] in priorities else len(priorities), bool(r.get('canonical_existing_path')), r['output_episode'])
        pending.sort(key=order)
        for row in pending:
            reconcile_existing_audits()
            if row.get('status') == 'needs_analysis':
                s = read(state_path(row))
                key = s.get('attempt', row['source_episode'].replace('/', '_')+'_predispatch')
                if not read(R/'retry_authorizations'/(key+'.json')):
                    continue
            try:
                collect_one(row)
            except Exception as exc:
                s = read(state_path(row))
                s.update(phase='needs_analysis', source=row['source_episode'],
                         error=repr(exc), traceback=traceback.format_exc(), failed_unix=time.time())
                save(state_path(row), s)
                update_row(row, status='needs_analysis')
                phase('source_needs_analysis_continue_other_sources', row,
                      error=repr(exc), attempt=s.get('attempt'))
                live = worker()
                if not live or live.get('state') != 'ready':
                    # Do not dispatch over an in-flight or poisoned context.
                    while not worker() or worker().get('state') != 'ready':
                        phase('resident_diagnosis_wait', row, worker=worker())
                        time.sleep(30)
        rows = mapping()['rows']
        if all(r.get('status') in ('remote_verified', 'existing_fully_verified') for r in rows):
            phase('all_150_sources_verified')
            d = read(T/'reports/batch_progress.json')
            d.update(completed=True, completed_unix=time.time())
            save(T/'reports/batch_progress.json', d)
            return
        phase('supervision_wait_for_existing_audits_or_diagnosed_retry')
        time.sleep(30)


if __name__ == '__main__':
    main()
