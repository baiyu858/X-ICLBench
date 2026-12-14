"""Recapture audited winding or unnecessary parking, with verified rollback copies."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from audit_arm_motion import review_capture, review_physics, review_tcp
from audit_sweep_motion import audit
from collect_clean import (ROOT, TransientWorkerError, choose_physics, existing_task_worker,
                           gpu_memory, host_memory, read, run_worker, write)
from collect_hard import ARCHIVE, GRASPS, file_hash, verify_scene, plan_options
from validate_clean import check

REPORT=ROOT/'reports/motion_review_074'
CLEAN=ROOT/'datasets/clean'
LOCAL_HARD_INDEX = ROOT/'reports/hard_batch/index.json'
ARCHIVE_RETRY_SECONDS = 120
ARCHIVE_UNAVAILABLE = REPORT/'archive_unavailable'


class ArchiveUnavailable(RuntimeError):
    """A verified local capture is waiting for the archive filesystem."""


def run(gpu,slot,suite,index,path,options):
    args=['bash','tools/run_isolated.sh',str(gpu),'tools/human_sweep_expert.py',
          '--gpu',str(gpu),'--layout-id',str(index),'--output',str(path),'--compact-motion']
    if suite=='hard':
        args.append('--hard')
    log = path.with_suffix('.log')
    code=run_worker(args+options,slot,log,(path,),4500)
    result=path/'result.json'
    data = read(result) if result.is_file() else {}
    if not data.get('result_complete') and code in (-15,-9,0,137,143):
        raise TransientWorkerError(f'Worker stopped before finishing (exit {code}); {log}')
    if code or not data.get('success'):
        raise RuntimeError(data.get('error',f'Worker exit {code}; {log}'))


def digest_files(path):
    return {f.name:file_hash(f) for f in sorted(path.iterdir()) if f.is_file()}


def replace_verified(target,candidate):
    """Copy to the publication volume, verify it, then swap with rollback."""
    backup=REPORT/'originals'/target.parent.name/target.name
    retired=target.with_name(f'.{target.name}.motion_original')
    if retired.is_dir() and not target.exists():
        retired.rename(target)
    backup.parent.mkdir(parents=True,exist_ok=True)
    if not backup.exists():
        temp=backup.with_suffix(f'.{time.time_ns()}.copy')
        try:
            shutil.copytree(target,temp)
            if digest_files(target)!=digest_files(temp):
                raise RuntimeError('Original episode backup checksum mismatch')
        except BaseException:
            if temp.exists():
                shutil.rmtree(temp)
            raise
        temp.rename(backup)
    original=digest_files(backup)
    hashes=digest_files(candidate)
    published = digest_files(target)
    if published==hashes:
        if retired.is_dir() and digest_files(retired)==original:
            shutil.rmtree(retired)
        shutil.rmtree(candidate)
        return
    if published!=original:
        raise RuntimeError('Published episode changed while validating its replacement')
    stage=target.with_name(f'.{target.name}.{time.time_ns()}.motion_replacement')
    try:
        shutil.copytree(candidate,stage)
        if digest_files(stage)!=hashes:
            raise RuntimeError('Replacement checksum mismatch')
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    target.rename(retired)
    try:
        stage.rename(target)
        if digest_files(target)!=hashes:
            raise RuntimeError('Published replacement checksum mismatch')
    except BaseException:
        if target.exists():
            target.rename(stage)
        retired.rename(target)
        raise
    shutil.rmtree(retired)
    shutil.rmtree(candidate)


def publish_capture(suite,target,capture):
    evidence = read(capture/'acceptance.json')
    if suite=='hard':
        manifest = capture/'file_sha256.json'
        if not manifest.is_file():
            write(manifest,digest_files(capture))
        hashes = digest_files(capture)
        hashes.pop(manifest.name)
        if hashes!=read(manifest) or hashes.get('result.json')!=evidence['result_sha256']:
            raise ValueError(f'Staged capture checksum mismatch: {capture}')
        if ARCHIVE_UNAVAILABLE.exists():
            raise ArchiveUnavailable(f'{target.name} is validated and staged locally')
    try:
        replace_verified(target,capture)
    except OSError as exc:
        if suite!='hard':
            raise
        raise ArchiveUnavailable(f'{target.name} is validated and staged locally; {exc}') from exc
    return evidence


def archived_acceptance(suite,index,cached):
    if suite=='hard':
        return cached.get(index,{})
    return read(CLEAN/f'episode_{index:03}'/'acceptance.json')


def usable(path,row):
    result=path/'result.json'
    if not result.is_file():
        return False
    data=read(result)
    return (data.get('success') and data.get('arm_motion_protocol')=='compact_motion_final'
            and data.get('source_id')==row['source_id']
            and (path/'object_state_30hz.jsonl').is_file()
            and not review_physics(path) and not audit(path)['requires_recollection'])


def collect(suite,row,gpu,slot,variant):
    folder = REPORT/suite/f"episode_{row['index']:03}"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'recapture.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return collect_locked(suite,row,gpu,slot,variant,folder)


def recapture_in_progress(suite,index):
    marker = REPORT/suite/f'episode_{index:03}'/'recapture.lock'
    try:
        with marker.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def collect_locked(suite,row,gpu,slot,variant,folder):
    index=row['index']
    name=f'episode_{index:03}'
    target=(ARCHIVE if suite=='hard' else CLEAN)/name
    for ready in sorted(folder.glob('*/capture_*/acceptance.json'),reverse=True):
        record = read(ready)
        if (record.get('source_id')==row['source_id'] and record.get('video_decoded')
                and record.get('arm_motion_audit',{}).get('protocol')=='compact_motion_final'):
            return publish_capture(suite,target,ready.parent)
    reference=folder/'reference'
    reference.mkdir(exist_ok=True)
    for name in ('result.json','layout.json','source_layout.json','joint.parquet'):
        if not (reference/name).is_file():
            shutil.copy2(target/name,reference/name)
    attempt=folder/f'{time.time_ns()}_{variant:02}'
    attempt.mkdir()
    history=list(folder.glob('*/physics'))
    if suite=='hard' and index==74:
        history += [REPORT/'pilot074_a',REPORT/'pilot074_b']
    rejected=set()
    for path in folder.glob('*/failure.json'):
        failure=read(path)
        if failure.get('bad_replay'):
            rejected.add(failure['physics'])
    physical=next((path for path in sorted(history,reverse=True)
                   if str(path) not in rejected and usable(path,row)),None)
    capture=attempt/'capture'
    try:
        if physical is None:
            physical=attempt/'physics'
            old=read(reference/'result.json')
            grip,pitches,pan=GRASPS[variant%len(GRASPS)]
            if variant==0:
                source = Path(old['replay'])/'result.json' if old.get('replay') else None
                if source and source.is_relative_to(ROOT) and source.is_file():
                    old = {**old,**read(source)}
                grip=str(old.get('grip_at_x',grip))
                pitches=list(map(str,old.get('grasp_pitches') or pitches))
                pan=list(map(str,old.get('pan_grasp_pitches') or pan))
            options=['--asset-profile',old.get('asset_profile','beveled'),'--grip-at-x',grip,
                     '--grasp-pitches',*pitches,'--pan-grasp-pitches',*pan]
            if (not variant and old.get('near_sweep_first')) or variant%2:
                options.append('--near-sweep-first')
            if variant>=8:
                prior=sorted(path for path in folder.glob('*/physics/result.json') if read(path).get('error'))
                if suite=='hard':
                    adjusted = plan_options(row,variant,prior)
                else:
                    adjusted = choose_physics(row,variant,prior[-1] if prior else None,human_technique=True)
                if '--prior-unreachable' in adjusted:
                    options = adjusted
            if '--prior-unreachable' not in options:
                options+=['--layout-reference',str(reference)]
            run(gpu,slot,suite,index,physical,options)
            if not usable(physical,row):
                raise ValueError('Physical motion failed the stage or winding audit')
        modes=([],['--restore-replay-state']) if suite=='hard' else (['--restore-replay-state'],[])
        failures=[]
        for n,mode in enumerate(modes):
            capture=attempt/f'capture_{n}'
            try:
                run(gpu,slot,suite,index,capture,['--record','--replay',str(physical),*mode])
                evidence=check(capture,row)
                flags=review_capture(capture)+review_tcp(capture)
                if flags:
                    raise ValueError(f'Executed motion flags: {flags}')
                break
            except (RuntimeError,ValueError) as exc:
                failures.append(exc)
        else:
            transient = next((exc for exc in failures if isinstance(exc,TransientWorkerError)),None)
            if transient is not None:
                raise transient
            raise RuntimeError(f'Both independent replays failed: {failures[-1]}')
        evidence.update(exit_code=0,gpu=gpu,slot=slot,physics_result=str((physical/'result.json').relative_to(ROOT)),
                        arm_motion_audit=dict(protocol='compact_motion_final',flags=[]))
        if suite=='hard':
            evidence.update(verify_scene(capture,row),archive=target.name)
        write(capture/'acceptance.json',evidence)
        return publish_capture(suite,target,capture)
    except (RuntimeError,ValueError,OSError,KeyError) as exc:
        write(attempt/'failure.json',dict(error=str(exc),physics=str(physical),
              transient=isinstance(exc,(TransientWorkerError,ArchiveUnavailable)),
              bad_replay=str(exc).startswith('Both independent replays failed')))
        raise


def update_hard_index():
    with (REPORT/'hard_index.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        entries=[read(path/'acceptance.json') for path in sorted(ARCHIVE.glob('episode_[0-9][0-9][0-9]'))]
        if len(entries)!=75:
            raise ArchiveUnavailable('Waiting for all 75 hard episode directories to be readable')
        index=read(LOCAL_HARD_INDEX)
        index.update(episodes=entries,accepted=len(entries))
        write(ARCHIVE/'index.json',index)
        write(LOCAL_HARD_INDEX,index)
        return {row['index']:row for row in entries}


def update_clean_index():
    paths = sorted(CLEAN.glob('episode_[0-9][0-9][0-9]'))
    write(CLEAN/'index.json',[read(path/'acceptance.json') for path in paths])


def pending_priority_trials():
    command = subprocess.check_output(['ps','-u',str(os.getuid()),'-o','args='],text=True)
    active = set()
    for line in command.splitlines():
        if 'tools/human_sweep_expert.py' not in line or '_priority/physics ' not in line:
            continue
        for argument in line.split():
            if argument.endswith('_priority/physics'):
                episode = Path(argument).parent.parent
                if episode.parent.parent==REPORT and episode.name[-3:].isdecimal():
                    active.add((episode.parent.name,int(episode.name[-3:])))
    return {(suite,index) for suite,index in active if not any(
        read(path).get('success') for path in
        (REPORT/suite/f'episode_{index:03}').glob('*_priority/physics/result.json'))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus',type=int,nargs='+',default=[4,5,7,2])
    parser.add_argument('--max-attempts',type=int,default=12)
    parser.add_argument('--slots',type=int,choices=(1,2,3),default=2)
    args=parser.parse_args()
    if not 1<=len(args.gpus)==len(set(args.gpus))<=4:
        parser.error('Use at most four physical GPUs')
    tables={suite:{row['index']:row for row in read(path)['episodes']} for suite,path in
            [('clean',ROOT/'layouts/source_index.json'),('hard',ROOT/'layouts/hard/source_index.json')]}
    queue=[]
    done={}
    cached_hard = {row['index']:row for row in read(LOCAL_HARD_INDEX)['episodes']}
    for suite in ('hard','clean'):
        for row in read(REPORT/f'{suite}_before.json'):
            if not row.get('flags'):
                continue
            name = row['episode']
            index = int(name[-3:])
            accepted = archived_acceptance(suite,index,cached_hard)
            if accepted.get('arm_motion_audit',{}).get('protocol')=='compact_motion_final':
                done[f'{suite}_{index:03}'] = accepted
                continue
            jobs_on_disk = (REPORT/suite/name).glob('*_[0-9][0-9]/failure.json')
            variants = {int(job.parent.name[-2:]) for job in jobs_on_disk if not read(job).get('transient')}
            variant = next((n for n in range(args.max_attempts) if n not in variants),0)
            queue.append((suite,index,variant))
    queue.sort(key=lambda row:(row[:2]!=('hard',74),row[0]!='hard',row[1]))
    expected = len(queue)+len(done)
    errors={}
    startup_retries={}
    pool=ThreadPoolExecutor(len(args.gpus)*args.slots)
    jobs={}
    launched={}
    last_index_attempt=0
    index_version=0
    synced_version=-1
    index_future=None
    index_pool=ThreadPoolExecutor(1)
    ARCHIVE_UNAVAILABLE.touch()
    archive_delays={}
    while queue or jobs or index_version!=synced_version:
        ready=wait(jobs,timeout=10,return_when=FIRST_COMPLETED)[0] if jobs else []
        for future in ready:
            gpu,slot,suite,i,variant=jobs.pop(future)
            key=f'{suite}_{i:03}'
            try:
                done[key]=future.result()
                errors.pop(key,None)
                if suite=='hard':
                    cached_hard[i]=done[key]
                    index_version+=1
                    last_index_attempt=0
                else:
                    update_clean_index()
                print('replaced',key,flush=True)
            except ArchiveUnavailable as exc:
                errors[key]=str(exc)
                if not ARCHIVE_UNAVAILABLE.exists():
                    ARCHIVE_UNAVAILABLE.touch()
                    index_version+=1
                    last_index_attempt=0
                archive_delays[key]=time.monotonic()+ARCHIVE_RETRY_SECONDS
                queue.append((suite,i,variant))
                print('staged',key,str(exc)[:300],flush=True)
            except (RuntimeError,ValueError,OSError,KeyError) as exc:
                errors[key]=str(exc)
                retry_key = (suite,i,variant)
                attempt = startup_retries.get(retry_key,0)
                if isinstance(exc,TransientWorkerError) and attempt<2:
                    startup_retries[retry_key] = attempt+1
                    queue.append(retry_key)
                elif variant+1<args.max_attempts:
                    queue.append((suite,i,variant+1))
                print(key,variant,str(exc)[:300],flush=True)
        if index_future is not None and index_future.done():
            try:
                cached_hard.update(index_future.result())
                ARCHIVE_UNAVAILABLE.unlink(missing_ok=True)
                synced_version=index_check_version
            except (ArchiveUnavailable,OSError) as exc:
                ARCHIVE_UNAVAILABLE.touch()
                print('archive index deferred',str(exc)[:300],flush=True)
            index_future=None
        if (index_future is None and index_version!=synced_version
                and time.monotonic()-last_index_attempt>=ARCHIVE_RETRY_SECONDS):
            last_index_attempt=time.monotonic()
            index_check_version=index_version
            index_future=index_pool.submit(update_hard_index)
        try:
            memory=gpu_memory() if queue else {}
            priority=pending_priority_trials() if queue else set()
        except (OSError,subprocess.SubprocessError):
            memory={}
        for slot in range(args.slots):
            for gpu in args.gpus:
                if (not queue or memory.get(gpu,0)<18000 or host_memory()<23+2*len(jobs)
                        or time.monotonic()-launched.get(gpu,0)<45
                        or any(job[:2]==(gpu,slot) for job in jobs.values())
                        or existing_task_worker(gpu,slot)):
                    continue
                next_job = next((index for index,job in enumerate(queue) if job[:2] not in priority
                                 and not recapture_in_progress(*job[:2])
                                 and not (ARCHIVE_UNAVAILABLE.exists()
                                          and f'{job[0]}_{job[1]:03}' in archive_delays)
                                 and archive_delays.get(f'{job[0]}_{job[1]:03}',0)<=time.monotonic()),None)
                if next_job is None:
                    continue
                suite,i,variant=queue.pop(next_job)
                key=f'{suite}_{i:03}'
                accepted=archived_acceptance(suite,i,cached_hard)
                if accepted.get('arm_motion_audit',{}).get('protocol')=='compact_motion_final':
                    done[key]=accepted
                    continue
                future=pool.submit(collect,suite,tables[suite][i],gpu,slot,variant)
                jobs[future]=(gpu,slot,suite,i,variant)
                launched[gpu]=time.monotonic()
                print('running',key,variant,gpu,slot,flush=True)
        write(REPORT/'status.json',dict(expected=expected,done=sorted(done),failed=errors,
              active=[list(job) for job in jobs.values()],pending=[list(row) for row in queue]))
        if not jobs and (queue or index_version!=synced_version):
            time.sleep(10)
    pool.shutdown()
    index_pool.shutdown()
    update_clean_index()
    return int(len(done)!=expected)


if __name__=='__main__':
    with (REPORT/'recapture.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(main())
