"""Collect frozen source-paired clean slots; preserve failed attempts and resume safely."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate_episode import validate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def episode_processes(out):
    target = str(out.resolve()).encode()
    result = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            args = (p/'cmdline').read_bytes().split(b'\0')
            if len(args)>3 and args[1]==b'-u' and args[2].endswith(b'run_icl002.py') and target in args:
                pid = int(p.name)
                if os.getpgid(pid)==pid: result.append(pid)
        except OSError: pass
    return result


def episode_guards(out):
    target=str(out.resolve()).encode();result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().split(b'\0')
            if len(args)>2 and args[1].endswith(b'resource_run_new_servers.py') and target in args:
                pid=int(p.name)
                if os.getpgid(pid)==pid:result.append(pid)
        except OSError:pass
    return result


def stop_owned(out, process):
    pids = episode_processes(out)
    for pid in pids:
        try: os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError: pass
    deadline = time.monotonic()+15
    while process.poll() is None and time.monotonic()<deadline: time.sleep(.5)
    for pid in episode_processes(out):
        try: os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError: pass
    if process.poll() is None:
        process.terminate()
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired: process.kill(); process.wait()


class AttachedEpisode:
    """Monitor an already admitted episode when replacing only its CPU scheduler."""
    def __init__(self, out): self.out=out
    def poll(self): return None if episode_processes(self.out) or episode_guards(self.out) else 0
    def terminate(self):
        for pid in episode_processes(self.out)+episode_guards(self.out):
            try: os.killpg(pid,signal.SIGTERM)
            except ProcessLookupError: pass
    def kill(self):
        for pid in episode_processes(self.out)+episode_guards(self.out):
            try: os.killpg(pid,signal.SIGKILL)
            except ProcessLookupError: pass
    def wait(self, timeout=None):
        started=time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic()-started>timeout:
                raise subprocess.TimeoutExpired('attached own episode',timeout)
            time.sleep(.5)
        return 0


def revision(original, directory, number, failures):
    """Original model/scale preserved; small pose changes recorded after failure only."""
    assert failures and all(Path(f['result']).is_file() for f in failures)
    scene = yaml.safe_load(original.read_text())
    # Move task objects 1cm toward the bases per revision; small mug yaw perturbation.
    delta_y = -.01*number
    changes = []
    for name in ('mug0','cup_holder'):
        before = scene['objects'][name]['pos'].copy()
        scene['objects'][name]['pos'][1] += delta_y
        changes.append(dict(object=name, field='pos', before=before, after=scene['objects'][name]['pos'].copy()))
    q = scene['objects']['mug0']['quat']; angle = math.radians(3 if number==1 else -3)
    before = q.copy(); w,z = math.cos(angle/2),math.sin(angle/2)
    scene['objects']['mug0']['quat'] = [w*q[0]-z*q[3], w*q[1]-z*q[2], w*q[2]+z*q[1], w*q[3]+z*q[0]]
    changes.append(dict(object='mug0',field='quat',before=before,after=scene['objects']['mug0']['quat']))
    pairing = scene['x5_pairing']; pairing['layout_adapted']=True
    pairing['adaptation_history']=[dict(revision=number, reason='Original physical execution failed',
        failures=failures, changes=changes)]
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('source_layout.json','source_scene_metadata.json'): shutil.copy2(original.parent/name,directory/name)
    out = directory/'scene_icl002.yml'; out.write_text(yaml.safe_dump(scene,sort_keys=False))
    layout = json.loads(original.with_name('layout.json').read_text())
    layout.update(scene_sha256=digest(out), layout_adapted=True, x5_pairing=pairing,
        effective_objects=scene['objects'], adaptation_history=pairing['adaptation_history'])
    (directory/'layout.json').write_text(json.dumps(layout,indent=2))
    return out


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--plan',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--guard',type=Path,required=True); p.add_argument('--franka-config',type=Path,required=True)
    p.add_argument('--gpus',default='0,1'); p.add_argument('--max-attempts',type=int,default=3)
    a=p.parse_args(); a.plan=a.plan.resolve(); a.out=a.out.resolve()
    plan=json.loads((a.plan/'plan.json').read_text())
    assert plan['batch_authorized'] and plan['clean']==75 and plan['hard']==0
    assert digest(a.franka_config)==plan['common_sha256'], 'Central configuration changed: freeze a new plan'
    gpus=[int(x) for x in a.gpus.split(',')]; a.out.mkdir(parents=True,exist_ok=True)
    collector_lock=(a.out/'.collector.lock').open('a')
    fcntl.flock(collector_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=threading.Lock(); halt=threading.Event(); states={}
    for row in plan['rows']:
        idx=row['episode_id']; existing=a.out/'slot_status'/f'{idx:03d}.json'
        states[idx]=json.loads(existing.read_text()) if existing.exists() else dict(state='pending',episode_id=idx)

    def publish(index=None, item=None):
        with lock:
            if index is not None:
                states[index]=item; atomic_json(a.out/'slot_status'/f'{index:03d}.json',item)
            counts={s:sum(x['state']==s for x in states.values()) for s in ('pending','running','accepted','failed','paused')}
            overall='paused' if halt.is_set() else ('complete' if counts['accepted']==75 else 'running')
            atomic_json(a.out/'collection_status.json',dict(state=overall,clean_target=75,hard_target=0,
                counts=counts,updated_unix_s=time.time(),common_source=str(a.franka_config),common_sha256=plan['common_sha256'],
                plan=str(a.plan),data=str(a.out/'data/clean'),slots=states))

    def run(row,gpu):
        idx=row['episode_id']; slot=f'episode_{idx:03d}'; original=Path(row['scene'])
        assert digest(original)==row['scene_sha256']
        if states[idx]['state']=='accepted':
            validate(a.out/'data/clean'/slot); return
        failures=[]
        for number in range(a.max_attempts):
            if halt.is_set(): return
            if (digest(a.franka_config)!=plan['common_sha256']
                or digest(a.franka_config.parent/'collection_profile.yml')!=plan['collection_profile_sha256']
                or shutil.disk_usage(a.out).free<20*1024**3):
                halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='configuration changed or shared disk below20GiB'));return
            attempt=a.out/'attempts'/slot/f'attempt_{number:02d}'
            active_pids=episode_processes(attempt)+episode_guards(attempt)
            if active_pids:
                try:
                    argv=(Path('/proc')/str(active_pids[0])/'cmdline').read_bytes().split(b'\0')
                    gpu=int(argv[argv.index(b'--gpu')+1])
                except (OSError,ValueError,IndexError):pass
                attached=AttachedEpisode(attempt)
                publish(idx,dict(state='running',episode_id=idx,gpu=gpu,attempt=number,
                    output=str(attempt),scene=str(original),side=row['side'],adopted_running_episode=True))
                started=time.monotonic()
                while attached.poll() is None:
                    marker_path=attempt/'shutdown_ready.json'
                    if marker_path.exists():
                        try:
                            if json.loads(marker_path.read_text())['all_managed_writers_closed']:
                                stop_owned(attempt,attached);break
                        except (ValueError,KeyError): pass
                    if time.monotonic()-started>1800:
                        stop_owned(attempt,attached);break
                    time.sleep(2)
                prior_log=a.out/'logs'/f'{slot}_attempt_{number:02d}.log'
                if prior_log.exists() and any(x in prior_log.read_text()[-8000:] for x in ('RESOURCE STOP:','REFUSED:')):
                    halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='adopted resource guard stopped/refused',log=str(prior_log)));return
            if (attempt/'result.json').exists():
                old=json.loads((attempt/'result.json').read_text())
                if not (attempt/'shutdown_ready.json').exists():
                    halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='prior attempt has not closed writers',output=str(attempt)));return
                if not old.get('accepted'):
                    if old.get('status') not in ('failed','completed'):
                        halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='prior attempt did not reach execution',output=str(attempt)));return
                    failures.append(dict(result=str(attempt/'result.json'),error=old.get('error'),evaluation=old.get('evaluation')))
                    continue
            scene=original if number==0 else a.out/'revisions'/slot/f'revision_{number:02d}'/'scene_icl002.yml'
            if number and not scene.exists(): scene=revision(original,scene.parent,number,failures)
            if attempt.exists() and not (attempt/'shutdown_ready.json').exists():
                halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='incomplete prior attempt needs inspection',output=str(attempt)));return
            report=None
            if not (attempt/'shutdown_ready.json').exists():
                runner=HERE.parent/f'icl002_hanging_mug_franka_{row["side"]}_fast30_close_smooth/run_icl002.py'
                cmd=[sys.executable,str(a.guard),'--gpu',str(gpu),'--reserve-ram-gib','20','--min-gpu-free-mib','16384','--',
                     sys.executable,'-u',str(runner),'--gpu',str(gpu),'--side',row['side'],'--table-style','clean',
                     '--config',str(scene),'--franka-config',str(a.franka_config),'--episode-id',str(idx),
                     '--seed',str(row['seed']),'--speed-profile','cautious','--out',str(attempt)]
                if row['side']=='right':cmd.append('--reuse-carry-plans')
                logfile=a.out/'logs'/f'{slot}_attempt_{number:02d}.log';logfile.parent.mkdir(exist_ok=True)
                publish(idx,dict(state='running',episode_id=idx,gpu=gpu,attempt=number,output=str(attempt),scene=str(scene),side=row['side']))
                with logfile.open('w') as stream:
                    proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    started=time.monotonic()
                    while proc.poll() is None:
                        if (attempt/'shutdown_ready.json').exists():
                            try:
                                marker=json.loads((attempt/'shutdown_ready.json').read_text())
                                if marker['all_managed_writers_closed']: stop_owned(attempt,proc);break
                            except (ValueError,KeyError): pass
                        if time.monotonic()-started>1800:
                            stop_owned(attempt,proc);break
                        time.sleep(2)
                    code=proc.poll()
                if code==75:
                    halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='resource guard refused/stopped',log=str(logfile)));return
            try:
                report=validate(attempt)
                actual=yaml.safe_load((attempt/'scene_config_used.yml').read_text())
                expected=yaml.safe_load(scene.read_text())
                assert digest(attempt/'franka_config_input.yml')==plan['common_sha256']
                assert digest(attempt/'franka_collection_profile_input.yml')==plan['collection_profile_sha256']
                for name in expected['objects']:
                    for key in ('category_idx','pos','quat','scale'):
                        assert actual['objects'][name].get(key)==expected['objects'][name].get(key),(name,key)
            except Exception as exc:
                result=attempt/'result.json'
                if not result.exists():
                    halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='no result to audit; do not adapt',output=str(attempt)));return
                failed=json.loads(result.read_text());failures.append(dict(result=str(result),error=failed.get('error'),validation_error=str(exc)))
                if failed.get('status') not in ('failed','completed') or not (attempt/'state.jsonl').exists():
                    halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='preflight/initialization failure; layout adaptation disallowed',error=str(exc)));return
                if failed.get('accepted'):
                    halt.set();publish(idx,dict(state='paused',episode_id=idx,reason='successful physics failed data validation',error=str(exc)));return
                continue
            target=a.out/'data/clean'/slot
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(attempt,target,copy_function=os.link,ignore=shutil.ignore_patterns('tmp','kit_runtime','__pycache__'))
            validate(target)
            publish(idx,dict(state='accepted',episode_id=idx,gpu=gpu,attempt=number,output=str(target),
                side=row['side'],source_episode=row['source_episode'],layout_adapted=number>0,frames=report['frames']))
            return
        publish(idx,dict(state='failed',episode_id=idx,failures=failures,reason='exhausted documented original/revised attempts'))

    def worker(worker_index,gpu):
        for row in plan['rows'][worker_index::len(gpus)]:
            if halt.is_set():break
            try:run(row,gpu)
            except Exception as exc:
                halt.set();publish(row['episode_id'],dict(state='paused',episode_id=row['episode_id'],reason='collector exception',error=repr(exc)))
    publish()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        tasks=[pool.submit(worker,i,gpu) for i,gpu in enumerate(gpus)]
        for f in tasks:f.result()
    if any(x['state']!='accepted' for x in states.values()):halt.set()
    publish()
    return 0 if all(x['state']=='accepted' for x in states.values()) else 2


if __name__=='__main__':raise SystemExit(main())
