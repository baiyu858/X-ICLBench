"""Render each accepted native motion once and install only audited clean episodes."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from gripper_visual import PROFILE, has_current_appearance
from install_replay import ARCHIVE, CANDIDATES, EPISODES, OLD_APPEARANCE, ROOT, install, read, write

RUN = ROOT / 'clean_collection'
SOURCES = ROOT / 'reports/physics_sources'
JOBS = ROOT / 'reports/replay_jobs'
EXPECTED = tuple(f'session_{i:03d}' for i in range(75))
LEGACY = {'session_000', 'session_022', 'session_067', 'session_069', 'session_070'}


def installed(session):
    folder = EPISODES / session
    if not (folder/'replay_audit.json').is_file():
        return False
    report, ep = read(folder/'replay_audit.json'), read(folder/'episode.json')
    return (has_current_appearance(ep) and report['passed'] is True
            and report['session'] == ep['human_reference']['session_id'] == session)


def source_for(session):
    for folder in (SOURCES/session, ARCHIVE/session, EPISODES/session):
        if (folder/'episode.json').is_file():
            return folder
    return None


def refresh_status():
    with (RUN/'replay_progress.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = RUN/'status.json'
        old = read(status) if status.exists() else {}
        if old and old.get('pipeline') != 'measured_state_pathtracing':
            ARCHIVE.mkdir(exist_ok=True)
            saved = ARCHIVE/'collector_status_before_pt.json'
            if not saved.exists():
                write(saved, old)
        done = [s for s in EXPECTED if installed(s)]
        sources = [s for s in EXPECTED if source_for(s) is not None]
        write(status, dict(task_id='ICL016', profile='clean', target=75, passed=len(done),
            status='completed' if len(done) == 75 else 'running', pipeline=PROFILE,
            updated_at=datetime.now(timezone.utc).isoformat(), installed_sessions=done,
            pending_sessions=[s for s in EXPECTED if s not in done],
            physics_sources=len(sources), physics_sessions=sources))
        return set(done)


@contextmanager
def lease(session):
    with (JOBS/(session+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def render(session, source, gpu, slot):
    output = CANDIDATES/session
    log = JOBS/f'{session}_{slot}_{time.time_ns()}.log'
    command = ['bash','run_native.sh','replay_capture.py','--source',str(source),
               '--output',str(output),'--gpu',str(gpu)]
    env = dict(os.environ, ICL016_CACHE_SLOT=slot)
    with log.open('x') as stream:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                              start_new_session=True) as proc:
            try:
                rc = proc.wait(timeout=5400)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise
    if rc or not (output/'replay_audit.json').is_file():
        raise RuntimeError(f'Replay exited with status {rc} and did not publish an audited episode; see {log}')


def worker(gpu, slot, include_legacy):
    JOBS.mkdir(parents=True, exist_ok=True)
    CANDIDATES.mkdir(exist_ok=True)
    cooldown = {}
    with (JOBS/(slot+'.worker.lock')).open('a') as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            done = refresh_status()
            if len(done) == 75:
                return
            for session in EXPECTED:
                if session in done or cooldown.get(session, 0) > time.monotonic():
                    continue
                candidate = CANDIDATES/session
                ready = (candidate/'replay_audit.json').is_file()
                source = source_for(session)
                if not ready and (source is None or (session in LEGACY and not include_legacy)):
                    continue
                with lease(session) as acquired:
                    if not acquired or installed(session):
                        continue
                    try:
                        if ((candidate/'replay_audit.json').is_file()
                                and not has_current_appearance(read(candidate/'episode.json'))):
                            archived = OLD_APPEARANCE/'candidates'/session
                            archived.parent.mkdir(parents=True, exist_ok=True)
                            candidate.rename(archived)
                        if not (candidate/'replay_audit.json').is_file():
                            if shutil.disk_usage(ROOT).free < 2 * 1024**3:
                                time.sleep(20)
                                break
                            print(f'Rendering {session} on GPU {gpu} from {source}', flush=True)
                            render(session, source, gpu, slot)
                        install(session)
                        refresh_status()
                    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
                        print(f'{session}: {exc}', flush=True)
                        cooldown[session] = time.monotonic() + 300
                break
            else:
                time.sleep(10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, choices=(0,1,6,7))
    parser.add_argument('--slot')
    parser.add_argument('--include-legacy', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.status:
        print(f'{len(refresh_status())}/75 corrected clean episodes installed')
    else:
        if args.gpu is None:
            parser.error('A worker needs --gpu')
        slot = args.slot or f'gpu{args.gpu}_worker'
        if not slot.replace('_','').replace('-','').isalnum():
            parser.error('Invalid cache slot')
        worker(args.gpu, slot, args.include_legacy)
