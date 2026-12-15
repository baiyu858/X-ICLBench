"""Inspect and recover only the registered ICL036 parallel batch."""
import argparse
import collections
import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

PROJECT = Path('/data0/kangning/icl036_pilot196_20261115/runtime')
TASK = PROJECT / 'workspace/franka_validation_kn/ICL036_organize_table'
ROOT = PROJECT / 'outputs/collection75_parallel_20261114_v1'
PYTHON = Path('/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python')
sys.path.insert(0, str(TASK))
import collect_native75 as collector
import icl036_parallel_worker as worker


def live_processes():
    result = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            if int(proc.name) == os.getpid():
                continue
            if any(a.decode(errors='replace') in (str(TASK / name) for name in ('icl036_parallel_worker.py', 'icl036_parallel_scheduler.py')) for a in args):
                result.append(dict(pid=int(proc.name), args=[a.decode(errors='replace') for a in args if a]))
        except (OSError, ValueError):
            pass
    return result


def inspect():
    plan = collector.json.loads((ROOT / 'plan.json').read_text())
    checks = dict(hardware=collector.digest(collector.HARDWARE) == plan['hardware_sha256'])
    changes = [name for name, digest in plan['source_hashes'].items() if collector.digest(TASK / name) != digest]
    from icl036_parallel_scheduler import available_memory
    return dict(host=socket.gethostname(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                states={split:dict(collections.Counter(row['state'] for row in plan['episodes'] if row['split'] == split)) for split in ('clean', 'hard')},
                status=json.loads((ROOT / 'status.json').read_text()), processes=live_processes(),
                available_memory_gib=round(available_memory()/1024**3, 2), hardware_matches=checks['hardware'],
                changed_native_sources=changes,
                attempts=[str(p.relative_to(ROOT)) for p in (ROOT / 'workers').glob('*/attempts/*')],
                claims=[p.name for p in (ROOT / 'claims').iterdir()],
                published={s:len(list((PROJECT / s).glob('episode_*'))) for s in ('clean', 'hard')})


def recover():
    evidence = inspect()
    if evidence['processes'] or evidence['attempts'] or any(evidence['published'].values()):
        raise RuntimeError('Recovery requires no live local processes, attempt payloads, or published outputs: ' + json.dumps(evidence))
    if not evidence['hardware_matches'] or evidence['changed_native_sources']:
        raise RuntimeError('Frozen input provenance differs; do not resume the old plan: ' + json.dumps(evidence))
    recovery = ROOT / ('recovery_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    recovery.mkdir()
    for name in ('plan.json', 'status.json'):
        shutil.copy2(ROOT / name, recovery / name)
    with worker.manifest_lock(ROOT):
        plan = json.loads((ROOT / 'plan.json').read_text())
        reset = []
        for row in plan['episodes']:
            if row['state'] == 'running':
                row['state'] = 'pending'
                row.pop('worker', None)
                reset.append(f"{row['split']}_{row['episode_id']:03d}")
        claims = ROOT / 'claims'
        claims.rename(recovery / 'claims')
        claims.mkdir()
        for local in (ROOT / 'workers').glob('*/plan.json'):
            snapshot = recovery / 'workers' / local.parent.name
            snapshot.mkdir(parents=True)
            shutil.copy2(local, snapshot / local.name)
            data = json.loads(local.read_text())
            for row in data['episodes']:
                if row['state'] == 'running':
                    row['state'] = 'pending'
                    row.pop('worker', None)
            collector.write(local, data)
            for name in ('logs', 'attempts'):
                (local.parent / name).mkdir(exist_ok=True)
        collector.write(ROOT / 'plan.json', plan)
        worker.save_progress(ROOT, plan)
    collector.write(recovery / 'receipt.json', dict(reset=reset, evidence=evidence))
    return dict(reset=reset, backup=str(recovery), state=inspect())


def start(gpus):
    existing = live_processes()
    if any('icl036_parallel_scheduler.py' in arg for p in existing for arg in p['args']):
        raise RuntimeError('A scheduler already exists: ' + json.dumps(existing))
    path = ROOT / 'scheduler_logs' / f'scheduler_{socket.gethostname()}_recovered_20261115.log'
    command = [str(PYTHON), '-u', str(TASK / 'icl036_parallel_scheduler.py'), '--root', str(ROOT), '--gpus', gpus,
               '--max-per-gpu', '8', '--poll-seconds', '60', '--speed-factor', '1.5', '--max-motion-seconds', '45']
    with path.open('a') as stream:
        process = subprocess.Popen(command, cwd=str(TASK), stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    return dict(pid=process.pid, command=command, log=str(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inspect', 'recover', 'start'])
    parser.add_argument('--gpus', default='0')
    args = parser.parse_args()
    print(json.dumps(inspect() if args.action == 'inspect' else recover() if args.action == 'recover' else start(args.gpus), indent=2))
