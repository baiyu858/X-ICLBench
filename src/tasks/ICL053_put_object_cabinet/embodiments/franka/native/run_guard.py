"""Task-scoped resource admission, atomic status, and conservative cleanup."""
import fcntl, hashlib, io, json, os, tarfile, time, uuid
from pathlib import Path

TASK = Path('/root/autodl-fs/ljx-f/official/ICL053_put_object_cabinet')
RUNTIME = Path('/root/autodl-tmp/ljx-f/icl053_pilot_runtime')
MIRROR = Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet')

def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str) + '\n')
    os.replace(tmp, path)

def resources():
    out = {}
    for name, path in [('system', '/'), ('data', '/root/autodl-tmp'), ('fs', str(TASK))]:
        st = os.statvfs(path)
        out[name] = {'available_bytes': st.f_bavail * st.f_frsize,
                     'total_bytes':st.f_blocks*st.f_frsize,
                     'free_inodes': st.f_favail, 'total_inodes':st.f_files,'path': path}
    return out

def admission(mode='start'):
    state = resources()
    soft = {'system': 8, 'data': 10, 'fs': 80}
    limits = {'system': 4, 'data': 5, 'fs': 30} if mode=='start' else {'system':2,'data':3,'fs':20}
    errors = [f'{name}: available space below {gib} GiB'
              for name, gib in limits.items()
              if state[name]['available_bytes'] < gib * 2**30]
    inode_limits = {}
    for name, row in state.items():
        if not row['total_inodes']:
            continue
        if name == 'fs':
            soft_inode, start_inode, emergency_inode = 20000, 5000, 2000
        else:
            total = row['total_inodes']
            soft_inode = max(10000, int(total * .10))
            start_inode = max(2500, int(total * .025))
            emergency_inode = max(1000, int(total * .01))
        inode_limits[name] = {'cleanup_below': soft_inode,
            'start_minimum': start_inode, 'emergency_minimum': emergency_inode}
        minimum = start_inode if mode == 'start' else emergency_inode
        if row['free_inodes'] < minimum:
            errors.append(f'{name}: fewer than {minimum} free inodes')
    pressure=[name for name,gib in soft.items() if state[name]['available_bytes']<gib*2**30]
    pressure += [name+'_inodes' for name,policy in inode_limits.items()
                 if state[name]['free_inodes'] < policy['cleanup_below']]
    return {'time': time.time(), 'mode':mode,'passed': not errors, 'errors': errors,
            'cleanup_pressure':pressure,'resources': state,'policy':{'soft_free_GiB':soft,
            'start_minimum_free_GiB':{'system':4,'data':5,'fs':30},
            'emergency_minimum_free_GiB':{'system':2,'data':3,'fs':20},
            'inode_limits':inode_limits}}

def _isolated_system_sshd(status):
    # OpenSSH privilege-separation network workers cannot traverse /root.
    # Exclude only this named system account with zero permitted/effective
    # capabilities; all root/task processes and other denied scans fail closed.
    import pwd, stat
    fields=dict(line.split(':',1) for line in status.splitlines() if ':' in line)
    try:
        uid=pwd.getpwnam('sshd').pw_uid
        root=Path('/root').stat()
        return (uid!=0 and fields.get('Name','').strip()=='sshd'
                and [int(v) for v in fields['Uid'].split()]==[uid]*4
                and int(fields['CapEff'].strip(),16)==0
                and int(fields['CapPrm'].strip(),16)==0
                and root.st_uid==0 and stat.S_IMODE(root.st_mode)==0o700)
    except (KeyError,ValueError):return False

def _open_file_inodes_once():
    """Conservative snapshot for closed-file cleanup; incomplete scan fails closed."""
    found=set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            status=(proc/'status').read_text()
            if _isolated_system_sshd(status):continue
            fds=list((proc/'fd').iterdir())
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            if not proc.exists():continue
            status=(proc/'status').read_text()
            if any(line.startswith('State:') and ('Z' in line or 'X' in line) for line in status.splitlines()):continue
            raise RuntimeError('Cannot inspect open files safely: '+str(proc)) from exc
        for fd in fds:
            try:
                st=fd.stat();found.add((st.st_dev,st.st_ino))
            except (FileNotFoundError,ProcessLookupError):
                continue
            except PermissionError as exc:
                try:status=(proc/'status').read_text()
                except FileNotFoundError:break
                if any(line.startswith('State:') and ('Z' in line or 'X' in line) for line in status.splitlines()):break
                identity='; '.join(line.strip() for line in status.splitlines() if line.startswith(('Name:','State:','Uid:')))
                raise RuntimeError('Cannot inspect open descriptor safely: '+str(fd)+' ['+identity+']') from exc
    return found

def open_file_inodes():
    # A process changing executable can briefly deny fd inspection. Retry the
    # whole snapshot; persistent denial aborts cleanup rather than guessing.
    for attempt in range(10):
        try:return _open_file_inodes_once()
        except RuntimeError:
            if attempt==9:raise
            time.sleep(.3)

def remove_closed_file(path, opened, min_age_s):
    path=Path(path)
    if path.is_symlink():return None
    try:st=path.stat()
    except FileNotFoundError:return None
    if not path.is_file() or st.st_nlink!=1 or (st.st_dev,st.st_ino) in opened:
        return None
    if time.time()-st.st_mtime<min_age_s:return None
    # Recheck identity immediately before deletion.
    current=path.lstat()
    if (current.st_dev,current.st_ino,current.st_mtime_ns,current.st_size)!=(st.st_dev,st.st_ino,st.st_mtime_ns,st.st_size):
        return None
    path.unlink()
    return {'file':str(path),'bytes':st.st_size,'inode':st.st_ino,'device':st.st_dev}


def clean_failed_media(opened=None):
    """Delete only closed, explicitly failed task attempts' bulk capture files.

    Keep result, configuration, code, and task trace for diagnosis. Never touch
    accepted or successful-but-unpublished captures or any linked delivery file.
    """
    opened=open_file_inodes() if opened is None else opened
    actions = []
    if not (TASK/'attempts').is_dir():return actions
    attempts=TASK/'attempts'
    if attempts.is_symlink() and attempts.resolve()!= (MIRROR/'attempts').resolve():
        raise RuntimeError('Refuse unexpected attempts symlink: '+str(attempts))
    for out in sorted(attempts.iterdir()):
        if out.is_symlink() or not out.is_dir():continue
        result_file = out / 'result.json'
        if result_file.is_symlink() or not result_file.is_file():
            continue
        try:
            result = json.loads(result_file.read_text())
        except (ValueError, OSError):
            continue
        if result.get('status') != 'failed' or result.get('accepted') or result.get('robot_task_success'):
            continue
        if time.time() - result_file.stat().st_mtime < 3600:
            continue
        removed = []
        for p in out.iterdir():
            if not p.is_symlink() and p.is_file() and p.suffix in ('.mp4', '.parquet'):
                st = p.stat()
                if st.st_nlink != 1 or (st.st_dev,st.st_ino) in opened:
                    continue
                removed.append({'file': p.name, 'bytes': st.st_size})
        if removed:
            manifest = {'attempt': str(out), 'time': time.time(), 'removed': removed,
                        'reason': 'Closed failed capture; diagnostic metadata and task trace retained'}
            atomic_json(out / 'failed_media_cleanup.json', manifest)
            actual=[]
            for item in removed:
                current=json.loads(result_file.read_text())
                if current.get('status')!='failed' or current.get('accepted') or current.get('robot_task_success'):break
                if time.time()-result_file.stat().st_mtime<3600:break
                row=remove_closed_file(out/item['file'],opened,0)
                if row is not None:actual.append(row)
            manifest['removed']=actual
            atomic_json(out/'failed_media_cleanup.json',manifest)
            if actual:actions.append(manifest)
    if actions:
        with (TASK / 'reports/cleanup_journal.jsonl').open('a') as stream:
            for row in actions:
                stream.write(json.dumps(row) + '\n')
    return actions

def clean_safe_caches(opened=None):
    """Only old pip download caches and completed task smoke captures.

    uv caches can hold build environments; they are deliberately excluded.
    Never visit auth/session history, other projects, installed environments,
    Omniverse/RTX/CUDA caches, shared assets, or live collector outputs.
    """
    opened=open_file_inodes() if opened is None else opened
    actions=[]
    roots=[Path('/root/.cache/pip')/name for name in ('http','http-v2','wheels','selfcheck')]
    candidates=[]
    for root in roots:
        if root.is_symlink() or not root.is_dir():continue
        candidates += [(p,7*86400,'old pip download cache') for p in root.rglob('*')
                       if not p.is_symlink() and p.is_file()]
    for name,receipt in [('warmup_capture_smoke','warmup_capture_smoke.json'),('batch_capture_smoke','batch_capture_smoke.json')]:
        report=TASK/'reports'/receipt
        if report.is_symlink() or (RUNTIME/name).is_symlink():continue
        if not report.exists() or time.time()-report.stat().st_mtime<3600:continue
        # Receipt confirms completion; never clear live capture outputs.
        try:
            heartbeat=json.loads((RUNTIME/'heartbeat.json').read_text())
            if heartbeat.get('capture') and Path(heartbeat.get('attempt',''))==RUNTIME/name:continue
        except (OSError,ValueError):continue
        candidates += [(p,3600,'completed task smoke capture; receipt retained')
                       for p in (RUNTIME/name).glob('*') if p.suffix in ('.mp4','.parquet')]
    for p,age,reason in candidates:
        if p.is_symlink():continue
        try:st=p.stat()
        except FileNotFoundError:continue
        if st.st_nlink!=1 or (st.st_dev,st.st_ino) in opened or time.time()-st.st_mtime<age:continue
        # Durable intent precedes deletion; success journal reflects actual removals.
        with (TASK/'reports/cleanup_intent.jsonl').open('a') as stream:
            stream.write(json.dumps({'time':time.time(),'file':str(p),'bytes':st.st_size,'reason':reason})+'\n')
        row=remove_closed_file(p,opened,age)
        if row is not None:
            row.update(reason=reason,time=time.time());actions.append(row)
    for root in roots:
        if root.is_symlink() or not root.is_dir():continue
        for folder in sorted(root.rglob('*'),key=lambda p:len(p.parts),reverse=True):
            if folder.is_symlink() or not folder.is_dir():continue
            try:
                st=folder.stat()
                if time.time()-st.st_mtime<7*86400 or (st.st_dev,st.st_ino) in opened:continue
                folder.rmdir()
            except OSError:continue
            actions.append({'file':str(folder),'bytes':0,'reason':'empty pip cache directory','time':time.time()})
    if actions:
        with (TASK/'reports/cache_cleanup_journal.jsonl').open('a') as stream:
            for row in actions:stream.write(json.dumps(row)+'\n')
    return actions

def _verified_nas_receipt(relative, source):
    """Accept a missing local delivery only when its exact NAS manifest was verified."""
    split,name=relative.parts
    if split not in ('clean','hard') or not name.startswith('episode'):
        return None
    receipt_path=TASK/'reports/nas_uploads'/f'{split}_{name}.json'
    if receipt_path.is_symlink() or not receipt_path.is_file():
        return None
    try:
        receipt=json.loads(receipt_path.read_text())
        manifest=receipt['manifest']
        expected_path=f'/nas/ouziyi/datasets/sim_franka/ICL053_put_object_cabinet/{split}/{name}'
        manifest_id=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        if (receipt.get('status')!='verified' or receipt.get('task')!='ICL053_put_object_cabinet'
                or receipt.get('split')!=split or receipt.get('episode')!=name
                or receipt.get('source_episode')!=source or receipt.get('nas_path')!=expected_path
                or receipt.get('manifest_id')!=manifest_id):
            return None
        required={'result.json','video.mp4','video_left_wrist.mp4','video_right_wrist.mp4',
                  'video_left_front.mp4','video_right_front.mp4','joint.parquet','ee_pose.parquet',
                  'ee_delta.parquet','action.parquet','depth.parquet','camera_pose.parquet'}
        if split=='hard':required.add('target_geometry.json')
        if not required.issubset(manifest):
            return None
        return manifest
    except (OSError,ValueError,KeyError,TypeError):
        return None


def verify_delivery_guard():
    """Check accepted local deliveries and exact NAS receipts, never mutate deliveries."""
    index=TASK/'reports/delivered_index.json'
    if not index.exists():return {'verified_episodes':0,'note':'no delivery index yet'}
    baseline_path=TASK/'reports/delivery_guard_baseline.json'
    baseline=json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    updated=dict(baseline);count=0;files_checked=0;published=0
    for row in json.loads(index.read_text())['episodes']:
        if not row.get('accepted'):continue
        source=row['source_episode'];out=Path(row['video']).parent
        # Fixed task roots only; inventory is a guard, not a cleanup candidate list.
        relative=out.relative_to(TASK)
        if relative.parts[0] not in ('clean','hard') or len(relative.parts)!=2:
            raise RuntimeError('Unexpected accepted episode path: '+str(out))
        if not out.exists():
            manifest=_verified_nas_receipt(relative,source)
            if manifest is None:
                raise RuntimeError('Accepted delivery is missing locally without a matching verified NAS receipt: '+str(out))
            count+=1;published+=1;files_checked+=len(manifest)
            continue
        result=json.loads((out/'result.json').read_text())
        if not result.get('accepted') or result.get('source_episode')!=source:
            raise RuntimeError('Accepted delivery metadata changed: '+str(out))
        current={}
        for p in out.rglob('*'):
            if p.is_symlink() or not p.is_file():continue
            stat=p.stat();value={'bytes':stat.st_size}
            if stat.st_size<=1024*1024:value['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            current[str(p.relative_to(out))]=value
        required_videos=('video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4')
        if not all(name in current for name in required_videos):
            raise RuntimeError('Accepted delivery lost a video: '+str(out))
        for name in ('joint.parquet','ee_pose.parquet','ee_delta.parquet','action.parquet','depth.parquet','camera_pose.parquet'):
            if name not in current:raise RuntimeError('Accepted delivery lost modality: '+str(out/name))
        key=str(relative)
        for name,expected in baseline.get(key,{}).items():
            if current.get(name)!=expected:raise RuntimeError('Protected delivery file changed: '+str(out/name))
        updated[key]=current;count+=1;files_checked+=len(current)
    if updated!=baseline:atomic_json(baseline_path,updated)
    return {'time':time.time(),'verified_episodes':count,'local_episodes':count-published,
            'nas_published_episodes':published,'files_checked':files_checked,
            'checks':'local files present with same size and small-file hashes; missing local outputs require exact verified NAS receipt'}

def cleanup_cycle():
    """Serialize cleanup callers, return measured changes or a diagnostic error."""
    paused=TASK/'reports/cleanup_paused.json'
    if paused.exists():return {'skipped':'automatic cleanup paused pending agent review','pause_record':str(paused)}
    with (RUNTIME/'cleanup.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'skipped':'another cleanup is active'}
        protected_before=verify_delivery_guard()
        before=resources();opened=open_file_inodes()
        failed=clean_failed_media(opened);caches=clean_safe_caches(opened)
        report={'time':time.time(),'before':before,'after':resources(),
                'failed_media_actions':failed,'cache_actions':caches,
                'protected_before':protected_before,'protected_after':verify_delivery_guard(),
                'deleted_bytes':sum(x['bytes'] for row in failed for x in row['removed'])+sum(x['bytes'] for x in caches)}
        atomic_json(TASK/'reports/last_cleanup.json',report)
        return report

def snapshot_mirror():
    """One portable archive on fs; verify all archived bytes before publication."""
    names=('code','configs','inputs','docs','reports')
    dest=TASK/'work_metadata_backup.tar.gz'
    temp=TASK/('.work_metadata_backup.'+uuid.uuid4().hex+'.tar.gz')
    inventory={}
    try:
        with tarfile.open(temp,'w:gz') as archive:
            for name in names:
                root=TASK/name
                for p in sorted(root.rglob('*')):
                    if p.is_symlink() or not p.is_file() or '__pycache__' in p.parts:continue
                    rel=str(Path(name)/p.relative_to(root))
                    data=p.read_bytes();info=tarfile.TarInfo(rel)
                    info.size=len(data);info.mtime=int(p.stat().st_mtime);info.mode=p.stat().st_mode & 0o777
                    archive.addfile(info,io.BytesIO(data));inventory[rel]=hashlib.sha256(data).hexdigest()
            manifest=json.dumps(inventory,sort_keys=True).encode()
            info=tarfile.TarInfo('SNAPSHOT_SHA256.json');info.size=len(manifest)
            archive.addfile(info,io.BytesIO(manifest))
        with tarfile.open(temp,'r:gz') as archive:
            for name,digest in inventory.items():
                if hashlib.sha256(archive.extractfile(name).read()).hexdigest()!=digest:
                    raise RuntimeError('Snapshot hash mismatch: '+name)
        os.replace(temp,dest)
        report={'time':time.time(),'archive':str(dest),'files':len(inventory),
                'size_bytes':dest.stat().st_size,'hashes_verified':True}
        atomic_json(TASK/'reports/storage_mirror_backup.json',report)
        return report
    finally:
        temp.unlink(missing_ok=True)

if __name__ == '__main__':
    print(json.dumps(admission(), indent=2))
