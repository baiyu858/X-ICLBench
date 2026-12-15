"""Final all-source SHA reconciliation, immutable NAS index, then own GPU release."""
import fcntl
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import atomic_publish_library as lib
from gpu_accounting import valid_pid
from sample_admission import C, P, T, save

BASE='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer'
INDEX_REMOTE=r'''
import ctypes,hashlib,json,os,pathlib,re,sys
x=json.load(sys.stdin);root=pathlib.Path(x['root']);expected=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/source_matched_reproduction_v1')
assert root==expected and root.is_dir() and not root.is_symlink()
assert re.fullmatch('[a-f0-9]{64}',x['sha256'])
data=x['contents'].encode('utf-8');assert hashlib.sha256(data).hexdigest()==x['sha256']
d=root/'_delivery_indices';assert not d.is_symlink();d.mkdir(exist_ok=True)
final=d/('delivery_index_'+x['sha256']+'.json');tmp=d/('.incoming_'+x['sha256']+'.json')
assert not final.is_symlink() and not tmp.is_symlink()
if final.exists():assert final.read_bytes()==data
else:
 with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 assert tmp.read_bytes()==data
 libc=ctypes.CDLL(None,use_errno=True)
 rc=libc.renameat2(-100,os.fsencode(tmp),-100,os.fsencode(final),1)
 if rc:raise OSError(ctypes.get_errno(),'No-replace index publication refused')
 fd=os.open(d,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
assert hashlib.sha256(final.read_bytes()).hexdigest()==x['sha256']
print(json.dumps(dict(sha256_verified=True,destination=str(final),size=len(data),sha256=x['sha256'])))
'''


def read(p):
    return json.loads(Path(p).read_text())


def release_own_compute():
    owner=read(T/'reports/owner.json')
    # All captures and publications are closed before a completion release.
    deadline=time.time()+120
    while valid_pid(read(T/'runtime/controller.json'),T) is not None and time.time()<deadline:
        time.sleep(2)
    assert valid_pid(read(T/'runtime/controller.json'),T) is None, 'Controller still active; defer release'
    worker=read(T/'runtime/worker.json');pid=valid_pid(worker,T)
    if pid is not None:
        assert worker['state']=='ready' and not (T/'runtime/request.json').exists()
        assert os.getpgid(pid)==pid
        os.killpg(pid,signal.SIGTERM)
        deadline=time.time()+30
        while valid_pid(worker,T) is not None and time.time()<deadline:time.sleep(1)
        if valid_pid(worker,T) is not None:
            os.killpg(pid,signal.SIGKILL)
            time.sleep(1)
        assert valid_pid(worker,T) is None
    with (C/'resources/admission.lock').open('a') as admission:
        fcntl.flock(admission,fcntl.LOCK_EX)
        with (C/'maintenance.lock').open('a') as maintenance:
            fcntl.flock(maintenance,fcntl.LOCK_EX)
            current=read(C/'claims/ICL005/owner.json')
            assert current['claim_id']==owner['claim_id']
            reservation=read(T/'reports/resource_reservation.json')
            assert reservation['claim_id']==owner['claim_id']
            reservation.update(status='completed',phase='all_150_verified_compute_released',processes=[],gpu_memory_mib={},worker_pid=None,automatic_capture_allowed=False,completed_unix=time.time())
            for s in reservation.get('storage',[]):s.update(remaining_bytes=0)
            save(C/'resources/reservations'/(reservation['reservation_id']+'.json'),reservation)
            save(T/'reports/resource_reservation.json',reservation)
            current.update(status='completed',pid=None,controller_pid=None,worker_pid=None,automatic_capture_allowed=False,automatic_restart_allowed=False,completed_unix=time.time())
            save(C/'claims/ICL005/owner.json',current);save(T/'reports/owner.json',current)
    return dict(released=True,previous_worker=worker,released_unix=time.time(),note='Only confirmed task-owned PID/start identity; shared environments and assets retained')


def main():
    rows=read(T/'reports/source_output_mapping.json')['rows']
    assert len(rows)==150 and all(r['status'] in ('remote_verified','existing_fully_verified') for r in rows)
    # Includes all original source JSON and the original historical destinations.
    # It never runs bind_current_sources, which would reset the completed map.
    from revalidate_nas_metadata import main as check_metadata
    check_metadata()
    from publish_one import REMOTE
    lib.REMOTE=REMOTE
    index_rows=[];proofs=[]
    for row in sorted(rows,key=lambda r:r['output_episode']):
        if row['status']=='remote_verified':
            receipt=read(row['publication_receipt']);assert receipt['status']=='remote_verified' and receipt['cleanup_complete']
            manifest=receipt['manifest'];mid=receipt['manifest_id'];destination=receipt['proof']['destination'];duration=receipt['duration_record']
        else:
            audit=read(row['full_audit']);assert audit['passed'] and audit['local_media_cleaned']
            proof=read(audit['full_hash_receipt']);manifest=proof['files'];destination=audit['remote']
            mid=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();duration=audit['physical']
        root,split,name=destination.rsplit('/',2)
        assert root in (BASE,BASE+'/source_matched_reproduction_v1')
        config=lib.sink_config();config['destination']=root
        proof=lib.remote(config,dict(mode='verify',split=split,name=name,manifest_id=mid,files=manifest),timeout=1200)
        assert proof['sha256_verified'] and proof['destination']==destination
        proofs.append(dict(source_episode=row['source_episode'],destination=destination,manifest_id=mid,proof=proof,verified_unix=time.time()))
        index_rows.append(dict(source_episode=row['source_episode'],source_number=row['source_number'],source_path=row['source_path'],source_layout_sha256=row['source_layout_sha256'],source_video=row['source_video'],franka_limit_s=row['franka_limit_s'],destination=destination,manifest_id=mid,file_count=len(manifest),duration_videos=duration['videos'],status=row['status'],canonical_existing_path=row.get('canonical_existing_path')))
        save(T/'reports/final_remote_reconciliation.json',dict(completed=len(proofs),total=150,rows=proofs,updated_unix=time.time()))
        print('final_remote_verified',len(proofs),row['source_episode'],flush=True)
    index=dict(schema='icl005_verified_source_delivery_index_v1',task='ICL005_beat_block_hammer',source_count=150,clean=75,hard=75,no_existing_overwrite=True,rows=index_rows)
    contents=json.dumps(index,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    (T/'reports/verified_delivery_index.json').write_text(contents)
    digest=hashlib.sha256(contents.encode()).hexdigest()
    lib.REMOTE=INDEX_REMOTE;config=lib.sink_config();config['destination']=BASE+'/source_matched_reproduction_v1'
    index_proof=lib.remote(config,dict(contents=contents,sha256=digest),timeout=1200)
    assert index_proof['sha256_verified']
    save(T/'reports/verified_delivery_index_publication.json',index_proof)
    release=release_own_compute()
    save(T/'reports/full_batch_final_report.json',dict(completed=True,qualified_sources=150,clean=75,hard=75,index=index_proof,final_reconciliation=str(T/'reports/final_remote_reconciliation.json'),compute_release=release,completed_unix=time.time()))
    progress=read(T/'reports/batch_progress.json');progress.update(completed=True,phase='all_150_verified_index_published_compute_released',index=index_proof,compute_released=True,completed_unix=time.time());save(T/'reports/batch_progress.json',progress)


if __name__=='__main__':
    main()
