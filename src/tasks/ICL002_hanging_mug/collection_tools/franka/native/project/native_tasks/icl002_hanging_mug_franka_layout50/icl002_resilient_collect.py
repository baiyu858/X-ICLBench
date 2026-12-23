"""Resume the frozen ICL002 batch; resource waits are polled every ten seconds."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml
from collect_formal_clean import atomic_json, digest, episode_processes, episode_guards, revision
from validate_episode import validate
from verified_migration import migration_record

GIB = 1024 ** 3
POLL_SECONDS = 10


def resource_failure(text, code=None):
    text = text.lower()
    return code in (-9, 137, 75) or any(x in text for x in (
        'out of memory', 'cuda_error_out_of_memory', 'resource stop',
        'no space left on device', 'errno 28', 'cannot allocate memory'))


def resource_snapshot(path):
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    host = int(mem['MemAvailable'].split()[0]) * 1024 / GIB
    root = Path('/sys/fs/cgroup')
    limit = (root/'memory.max').read_text().strip()
    used = int((root/'memory.current').read_text())
    stats = dict(line.split() for line in (root/'memory.stat').read_text().splitlines())
    clean = max(0, int(stats.get('inactive_file', 0)) - int(stats.get('file_dirty', 0))
                - int(stats.get('file_writeback', 0)))
    effective = host if limit == 'max' else min(host, max(0, int(limit)-used+clean)/GIB)
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True, timeout=8)
    gpus = {}
    for line in output.splitlines():
        index, free, utilization = (int(x.strip()) for x in line.split(','))
        gpus[index] = dict(free_mib=free, utilization=utilization)
    return dict(host_gib=host, effective_gib=effective,
                disk_free_gib=shutil.disk_usage(path).free/GIB, gpus=gpus)


def rss_gib(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'): return int(line.split()[1])*1024/GIB
    except OSError: pass
    return 0


def written_gib(path):
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [x for x in dirs if not x.startswith('.kit') and x not in ('kit_runtime', 'tmp')]
        for name in files:
            try: total += (Path(root)/name).stat().st_size
            except OSError: pass
    return total/GIB


def admission_reasons(snapshot, active, gpu, now, disk_floor=20, disk_per_job=1.5, ram_floor=52):
    # Pending initialization can grow after admission. Reserve the unallocated portion.
    initializing = [j for j in active if now-j['started'] < 120]
    ram_reserved = sum(max(0, 20-rss_gib(j['proc'].pid)) for j in initializing)
    # Reserve 10 GiB for each initializing job conservatively, even if partly allocated.
    gpu_reserved = sum(10240 for j in initializing if j['gpu'] == gpu)
    disk_reserved = sum(max(0, disk_per_job-written_gib(j['attempt'])) for j in active) if disk_per_job else 0
    reasons = []
    if snapshot['host_gib']-ram_reserved < ram_floor: reasons.append('host RAM')
    if snapshot['effective_gib']-ram_reserved < ram_floor: reasons.append('container RAM')
    if snapshot['gpus'][gpu]['free_mib']-gpu_reserved < 16384: reasons.append('GPU memory')
    if snapshot['disk_free_gib']-disk_reserved < disk_floor+disk_per_job: reasons.append('shared disk')
    return reasons


class AdoptedProcess:
    """Follow a detached, exact-output episode across a scheduler handoff."""
    def __init__(self, pid, attempt):
        self.pid = pid
        self.attempt = str(attempt.resolve()).encode()
        self.returncode = None
        self.identity = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]

    def poll(self):
        try:
            stat = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()
            args = Path(f'/proc/{self.pid}/cmdline').read_bytes().split(b'\0')
            if stat[0] != 'Z' and stat[19] == self.identity and self.attempt in args:
                return None
        except OSError: pass
        self.returncode = 0
        return 0

    def wait(self, timeout=None):
        started = time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic()-started >= timeout:
                raise subprocess.TimeoutExpired('adopted ICL002 episode', timeout)
            time.sleep(.2)
        return self.returncode


def scheduler_settings(out):
    settings = dict(disk_floor_gib=20, disk_per_job_gib=1.5, emergency_disk_floor_gib=4,
                    launch_interval_seconds=30, ram_floor_gib=52, emergency_ram_floor_gib=32)
    path = out/'scheduler_settings.json'
    if path.exists(): settings.update(json.loads(path.read_text()))
    assert .25 <= settings['emergency_disk_floor_gib'] <= settings['disk_floor_gib']
    assert settings['disk_per_job_gib'] >= 0
    assert 10 <= settings['launch_interval_seconds'] <= 120
    assert 16 <= settings['emergency_ram_floor_gib'] < settings['ram_floor_gib']
    return settings


def stop_job(job):
    proc = job['proc']
    if proc.poll() is None:
        try: os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
    job['stream'].close()


def stop_jobs_together(jobs):
    # Signal all writers first so a disk stop does not wait for each shutdown in turn.
    for job in jobs:
        if job['proc'].poll() is None:
            try: os.killpg(job['proc'].pid, signal.SIGTERM)
            except ProcessLookupError: pass
    deadline = time.monotonic()+5
    while time.monotonic() < deadline and any(j['proc'].poll() is None for j in jobs):
        time.sleep(.2)
    for job in jobs:
        if job['proc'].poll() is None:
            try: os.killpg(job['proc'].pid, signal.SIGKILL)
            except ProcessLookupError: pass
            job['proc'].wait()
        job['stream'].close()


def archive_interrupted(attempt, logfile, reason):
    stamp = str(time.time_ns())
    archive = attempt.parent/'interrupted'/f'{attempt.name}_{stamp}'
    if attempt.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        attempt.rename(archive)
    if logfile.exists():
        logfile.rename(logfile.with_name(logfile.stem+f'_interrupted_{stamp}.log'))
    atomic_json(attempt.parent/'recovery'/f'{stamp}.json',
                dict(reason=reason, preserved=str(archive), original=str(attempt), time=time.time()))
    if archive.exists():
        from failure_retention import record_closed_failure
        batch_root = attempt.parents[2]
        old_log = logfile.with_name(logfile.stem+f'_interrupted_{stamp}.log')
        record_closed_failure(batch_root, archive, int(attempt.parent.name.split('_')[-1]), old_log)


def checked_report(attempt, scene, plan):
    marker = json.loads((attempt/'shutdown_ready.json').read_text())
    assert marker.get('all_managed_writers_closed'), 'writers not closed'
    report = validate(attempt)
    assert digest(attempt/'franka_config_input.yml') == plan['common_sha256']
    assert digest(attempt/'franka_collection_profile_input.yml') == plan['collection_profile_sha256']
    actual = yaml.safe_load((attempt/'scene_config_used.yml').read_text())
    expected = yaml.safe_load(scene.read_text())
    for name, obj in expected['objects'].items():
        for key in ('category_idx', 'pos', 'quat', 'scale'):
            assert actual['objects'][name].get(key) == obj.get(key), (name, key)
    return report


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--franka-config', type=Path, required=True)
    p.add_argument('--workers-per-gpu', type=int, default=8)
    a = p.parse_args()
    assert 1 <= a.workers_per_gpu <= 8
    plan = json.loads((a.plan/'plan.json').read_text())
    assert plan['batch_authorized'] and plan['clean'] == 75 and plan['hard'] == 0
    lock = (a.out/'.collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = False
    def signal_stop(signum, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    states, pending, active = {}, [], []
    def setstate(idx, state, **values):
        item = dict(episode_id=idx, state=state, **values)
        states[idx] = item
        atomic_json(a.out/'slot_status'/f'{idx:03d}.json', item)

    for row in plan['rows']:
        idx = row['episode_id']
        assert digest(Path(row['scene'])) == row['scene_sha256']
        status = a.out/'slot_status'/f'{idx:03d}.json'
        old = json.loads(status.read_text()) if status.exists() else {}
        if old.get('state') == 'accepted':
            target=a.out/'data/clean'/f'episode_{idx:03d}'
            record=migration_record(target) if not target.exists() else None
            if record:
                assert record['plan_sha256']==digest(a.plan/'plan.json')
                assert record['episode_id']==idx
                old.update(migrated_to=record['destination'],migration_verified=True)
            else:
                validate(target)
            states[idx] = old
        elif old.get('state') == 'failed':
            states[idx] = old
        else:
            pending.append(dict(row=row, number=0, failures=[], infrastructure_retries=0))
            setstate(idx, 'pending')

    def prepare(item):
        row, number = item['row'], item['number']
        idx = row['episode_id']
        slot = f'episode_{idx:03d}'
        if number >= 3:
            setstate(idx, 'failed', failures=item['failures'], reason='exhausted documented physical attempts')
            return None
        attempt = a.out/'attempts'/slot/f'attempt_{number:02d}'
        logfile = a.out/'logs'/f'{slot}_attempt_{number:02d}.log'
        existing_pids = episode_processes(attempt)
        if episode_guards(attempt):
            raise RuntimeError(f'Unmanaged legacy episode guard: {attempt}')
        original = Path(row['scene'])
        scene = original if number == 0 else a.out/'revisions'/slot/f'revision_{number:02d}'/'scene_icl002.yml'
        if number and not scene.exists(): scene = revision(original, scene.parent, number, item['failures'])
        if existing_pids:
            assert len(existing_pids) == 1, f'Duplicate writers for {attempt}'
            pid = existing_pids[0]
            args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            gpu = int(args[args.index(b'--gpu')+1])
            ticks = float(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
            age = float(Path('/proc/uptime').read_text().split()[0])-ticks/os.sysconf('SC_CLK_TCK')
            setstate(idx, 'running', gpu=gpu, pid=pid, attempt=number, output=str(attempt),
                     scene=str(scene), side=row['side'], adopted_running_episode=True)
            print(f'[ADOPT] {slot} GPU{gpu} PID {pid}; writer continues', flush=True)
            return dict(item=item, attempt=attempt, logfile=logfile, scene=scene, gpu=gpu,
                        proc=AdoptedProcess(pid, attempt), stream=logfile.open('a'),
                        started=time.monotonic()-max(0, age))
        if (attempt/'result.json').exists() and (attempt/'shutdown_ready.json').exists():
            result = json.loads((attempt/'result.json').read_text())
            marker = json.loads((attempt/'shutdown_ready.json').read_text())
            if marker.get('all_managed_writers_closed'):
                if result.get('accepted'):
                    try:
                        report = checked_report(attempt, scene, plan)
                        target = a.out/'data/clean'/slot
                        if not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copytree(attempt, target, copy_function=os.link,
                                            ignore=shutil.ignore_patterns('tmp', 'kit_runtime', '__pycache__'))
                        validate(target)
                        setstate(idx, 'accepted', attempt=number, output=str(target), side=row['side'],
                                 source_episode=row['source_episode'], layout_adapted=number > 0, frames=report['frames'])
                        print(f'[ACCEPTED] {slot} attempt {number}', flush=True)
                    except Exception as exc:
                        setstate(idx, 'blocked', reason='successful physics failed data/provenance validation', error=repr(exc))
                    return None
                if result.get('status') in ('failed', 'completed') and (attempt/'state.jsonl').exists():
                    logtext = logfile.read_text(errors='replace')[-12000:] if logfile.exists() else ''
                    if resource_failure(str(result.get('error', ''))+' '+logtext):
                        archive_interrupted(attempt, logfile, 'resource failure; retain same scene and physical attempt')
                        return prepare(item)
                    item['failures'].append(dict(result=str(attempt/'result.json'), error=result.get('error'),
                                                 evaluation=result.get('evaluation')))
                    from failure_retention import record_closed_failure
                    record_closed_failure(a.out, attempt, idx, logfile)
                    item['number'] += 1
                    item['infrastructure_retries'] = 0
                    return prepare(item)
                setstate(idx, 'blocked', reason='nonphysical execution error', output=str(attempt), error=result.get('error'))
                return None
        if attempt.exists() or logfile.exists():
            archive_interrupted(attempt, logfile, 'resume interrupted attempt without layout adaptation')
        return dict(item=item, attempt=attempt, logfile=logfile, scene=scene)

    ready = []
    for item in pending:
        job = prepare(item)
        if job:
            (active if 'proc' in job else ready).append(job)
    next_launch = 0
    last_gpu = 1
    snapshot = {}
    try:
        while not stop and (ready or active):
            settings = scheduler_settings(a.out)
            config_ok = (digest(a.franka_config) == plan['common_sha256'] and
                         digest(a.franka_config.parent/'collection_profile.yml') == plan['collection_profile_sha256'])
            try: snapshot = resource_snapshot(a.out)
            except Exception as exc:
                print(f'[WAIT] resource query failed: {exc}', flush=True)
                time.sleep(POLL_SECONDS)
                continue
            for job in list(active):
                marker_path = job['attempt']/'shutdown_ready.json'
                marker = {}
                if marker_path.exists():
                    try: marker = json.loads(marker_path.read_text())
                    except ValueError: pass
                if marker.get('all_managed_writers_closed'):
                    stop_job(job)
                elif job['proc'].poll() is None and time.monotonic()-job['started'] < 1800:
                    continue
                else:
                    stop_job(job)
                active.remove(job)
                result = job['attempt']/'result.json'
                if marker.get('all_managed_writers_closed') and result.exists() and not job.get('resource_stop'):
                    following = prepare(job['item'])
                else:
                    logtext = job['logfile'].read_text(errors='replace')[-12000:]
                    resource_exit = job.get('resource_stop') or resource_failure(logtext, job['proc'].returncode)
                    item = job['item']
                    item['infrastructure_retries'] += 1
                    if resource_exit or item['infrastructure_retries'] <= 2:
                        archive_interrupted(job['attempt'], job['logfile'], 'resource stop' if resource_exit else 'infrastructure interruption')
                        following = prepare(item)
                    else:
                        setstate(item['row']['episode_id'], 'blocked', reason='repeated infrastructure failure; no layout adaptation',
                                 log=str(job['logfile']))
                        following = None
                if following: ready.append(following)
            if active and snapshot['disk_free_gib'] <= settings['emergency_disk_floor_gib']:
                print(f'[DISK PAUSE] remaining {snapshot["disk_free_gib"]:.2f}GiB; '
                      'stopping owned writers; supervisor stays alive and checks every 10 seconds', flush=True)
                for job in active: job['resource_stop'] = True
                stop_jobs_together(active)
            # Memory pressure sheds only the newest owned writer.
            elif active and (snapshot['effective_gib'] < settings['emergency_ram_floor_gib']
                           or snapshot['host_gib'] < settings['emergency_ram_floor_gib']
                           ):
                newest = active[-1]
                newest['resource_stop'] = True
                print('[RESOURCE STOP] preserving incomplete output; retry after resource recovery', flush=True)
                stop_job(newest)
            reasons = []
            if ready and time.monotonic() >= next_launch and config_ok:
                for gpu in sorted((0, 1), key=lambda g: (sum(j['gpu'] == g for j in active), g == last_gpu)):
                    if sum(j['gpu'] == gpu for j in active) >= a.workers_per_gpu: continue
                    reasons = admission_reasons(snapshot, active, gpu, time.monotonic(),
                                                settings['disk_floor_gib'], settings['disk_per_job_gib'],
                                                settings['ram_floor_gib'])
                    if reasons: continue
                    job = ready.pop(0)
                    row = job['item']['row']
                    runner = Path(__file__).resolve().parent.parent/f'icl002_hanging_mug_franka_{row["side"]}_fast30_close_smooth/run_icl002.py'
                    command = [sys.executable, '-u', str(runner), '--gpu', str(gpu), '--side', row['side'],
                               '--table-style', 'clean', '--config', str(job['scene']), '--franka-config', str(a.franka_config),
                               '--episode-id', str(row['episode_id']), '--seed', str(row['seed']),
                               '--speed-profile', 'cautious', '--out', str(job['attempt'])]
                    if row['side'] == 'right': command.append('--reuse-carry-plans')
                    job['logfile'].parent.mkdir(exist_ok=True)
                    job['stream'] = job['logfile'].open('w')
                    job['proc'] = subprocess.Popen(command, stdout=job['stream'], stderr=subprocess.STDOUT, start_new_session=True)
                    job.update(gpu=gpu, started=time.monotonic())
                    active.append(job)
                    setstate(row['episode_id'], 'running', gpu=gpu, pid=job['proc'].pid,
                             attempt=job['item']['number'], output=str(job['attempt']), scene=str(job['scene']), side=row['side'])
                    print(f'[START] episode_{row["episode_id"]:03d} GPU{gpu} PID {job["proc"].pid}', flush=True)
                    last_gpu = gpu
                    next_launch = time.monotonic()+settings['launch_interval_seconds']
                    break
            waiting = reasons or ([] if config_ok else ['configuration/provenance changed'])
            for job in ready:
                setstate(job['item']['row']['episode_id'], 'waiting_resources', reasons=waiting or ['launch queue'],
                         next_check_seconds=POLL_SECONDS, attempt=job['item']['number'])
            counts = {s: sum(v['state'] == s for v in states.values()) for s in sorted({v['state'] for v in states.values()})}
            state = 'running' if active else ('waiting_resources' if ready else 'complete_with_failures' if counts.get('failed') or counts.get('blocked') else 'complete')
            atomic_json(a.out/'collection_status.json', dict(state=state, clean_target=75, hard_target=0,
                        counts=counts, updated_unix_s=time.time(), check_interval_seconds=POLL_SECONDS,
                        workers_per_gpu=a.workers_per_gpu, active_by_gpu={g: sum(j['gpu'] == g for j in active) for g in (0, 1)},
                        resources=snapshot, wait_reasons=waiting, scheduler_settings=settings, common_source=str(a.franka_config),
                        common_sha256=plan['common_sha256'], plan=str(a.plan), data=str(a.out/'data/clean'), slots=states))
            print(f'[HEARTBEAT] active={len(active)} accepted={counts.get("accepted", 0)} '
                  f'RAM={snapshot["effective_gib"]:.1f}GiB disk={snapshot["disk_free_gib"]:.1f}GiB wait={waiting}', flush=True)
            if ready or active: time.sleep(POLL_SECONDS)
    finally:
        for job in active: stop_job(job)
        if stop:
            atomic_json(a.out/'supervisor_stopped.json', dict(time=time.time(), reason='operator signal', preserved_outputs=True))
    return 0


if __name__ == '__main__':
    sys.path.insert(0, '/autodl-fs/data/kangning')
    from failure_retention import ensure_service
    ensure_service()
    raise SystemExit(main())
