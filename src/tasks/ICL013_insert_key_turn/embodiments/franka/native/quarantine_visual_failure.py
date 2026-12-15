"""Reversibly quarantine this task's visually rejected NAS delivery, without deleting bytes."""
from pathlib import Path
import json,sys,time
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'))
import publish_nas as publisher
p=T/'reports/nas_uploads/clean_episode003.json';r=json.load(open(p));assert r['published_reverified'] and r['local_cleanup']['completed']
publisher.REMOTE=r'''
import pathlib,json,os,hashlib,fcntl,ctypes
x=json.load(__import__('sys').stdin);root=pathlib.Path(x['root']);assert str(root)=='/nas/ouziyi/datasets/sim_franka/ICL013_insert_key_turn'
assert x['manifest_id']=='293f8b4d487056e23cfde19e5840f6cfd93c272b657d8d93a66bfb4cc284a17d'
source=root/'clean/episode003';parent=root/'.diagnostics_visual_failure';destination=parent/('clean_episode003_'+x['manifest_id'][:12]);assert not source.is_symlink() and not parent.is_symlink()
parent.mkdir(exist_ok=True)
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert source.is_dir() and not destination.exists()
 for name,item in x['manifest'].items():
  q=source/name;assert q.is_file() and not q.is_symlink() and q.stat().st_size==item['size']
 assert hashlib.sha256((source/'result.json').read_bytes()).hexdigest()==x['manifest']['result.json']['sha256']
 libc=ctypes.CDLL(None,use_errno=True);rc=libc.renameat2(-100,os.fsencode(source),-100,os.fsencode(destination),1)
 if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 for directory in [source.parent,parent]:
  fd=os.open(directory,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 assert hashlib.sha256((destination/'result.json').read_bytes()).hexdigest()==x['manifest']['result.json']['sha256']
 print(json.dumps(dict(quarantined=True,path=str(destination),bytes_preserved=True,atomic_no_overwrite=True)))
'''
proof=publisher.remote(publisher.sink_config(),dict(manifest_id=r['manifest_id'],manifest=r['manifest']),timeout=600)
r.update(status='quarantined_visual_failure',quality_reason='Robot visual-instance meshes absent after hot scene resets; physical/data validation passed but visual review rejected',quarantine=proof,quarantined_at=time.time());archive=p.parent/'quarantined';archive.mkdir(exist_ok=True);(archive/('clean_episode003_'+r['manifest_id'][:12]+'.json')).write_text(json.dumps(r,indent=2));p.unlink()
d=json.load(open(T/'reports/batch_progress.json'));d.update(stage='paused_on_visual_error',error=r['quality_reason'],accepted=3,uploaded=3,remote_verified=3,cleaned_success=3,updated_at=time.time());(T/'reports/batch_progress.json').write_text(json.dumps(d,indent=2))
print(json.dumps(proof))
