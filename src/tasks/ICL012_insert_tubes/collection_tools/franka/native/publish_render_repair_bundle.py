"""Publish root audit and reproduction archives without replacing any NAS file."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

import nas_publish_render_repair
import nas_publish
from guard import atomic

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / 'reports/render_repair'
LOCAL = TASK / 'runtime/final_delivery'
REMOTE = r'''
import ctypes,fcntl,hashlib,json,os,pathlib,stat,sys,concurrent.futures
x=json.load(sys.stdin);root=pathlib.Path(x['root'])
assert root==pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes')
assert not root.is_symlink()
allowed={'shared_assets.tar.gz','task_reproduction.tar.gz','final_delivery_audit.json','final_nas_recheck.json','source_output_mapping.json','README.txt','ICL012_render_repair_retrospective.txt','SHA256SUMS.json','DELIVERY.json'}
assert set(x['files'])==allowed
stage=root/'.incoming_repair_delivery'/x['manifest_id']
assert len(x['manifest_id'])==64 and all(c in '0123456789abcdef' for c in x['manifest_id'])
assert not stage.parent.is_symlink() and not stage.is_symlink()
def check(item):
 p,row=item
 assert not p.is_symlink() and stat.S_ISREG(p.lstat().st_mode)
 h=hashlib.sha256()
 with p.open('rb') as f:
  assert os.fstat(f.fileno()).st_size==row['size']
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 assert h.hexdigest()==row['sha256'],str(p)
 return True
if x['mode']=='prepare':
 stage.mkdir(parents=True,exist_ok=True)
 print(json.dumps({'stage':str(stage)}));sys.exit()
assert x['mode']=='verify'
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert {p.name for p in stage.iterdir()}==allowed
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  assert all(pool.map(check,[(stage/n,row) for n,row in x['files'].items()]))
 for n in allowed:
  p=stage/n
  fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
  try:os.fsync(fd)
  finally:os.close(fd)
 for n in allowed:
  if (root/n).exists():check((root/n,x['files'][n]))
 libc=ctypes.CDLL(None,use_errno=True)
 for n in sorted(allowed-{'DELIVERY.json'})+['DELIVERY.json']:
  if not (root/n).exists():
   rc=libc.renameat2(-100,os.fsencode(stage/n),-100,os.fsencode(root/n),1)
   if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
  fd=os.open(root,os.O_DIRECTORY|os.O_NOFOLLOW)
  try:os.fsync(fd)
  finally:os.close(fd)
  check((root/n,x['files'][n]))
 print(json.dumps({'status':'bundle_published_and_reverified','files':x['files'],'root':str(root),'no_overwrite':True,'completion_marker':'DELIVERY.json'}))
'''


def main():
    config = nas_publish.sink_config()
    files = nas_publish.inventory(LOCAL)
    manifest_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    nas_publish.REMOTE = REMOTE
    # The episode-specific instrumentation wrapper is deliberately bypassed here.
    remote = nas_publish_render_repair._remote
    payload = dict(manifest_id=manifest_id, files=files)
    started = time.monotonic()
    stage = remote(config, dict(mode='prepare', **payload), timeout=120)['stage']
    ssh = ['ssh', '-F', '/dev/null', '-T', '-p', str(config['port']), '-i', config['identity_file'],
           '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=yes',
           '-o', 'HostKeyAlias=' + config['host_key_alias'], '-o', 'ServerAliveInterval=15',
           '-o', 'ServerAliveCountMax=3'] + nas_publish.multiplex_options()
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    subprocess.run(['rsync', '-rt', '--whole-file', '--partial', '--protect-args', '--info=progress2,stats2',
                    '--timeout=90', '-e', shlex.join(ssh), str(LOCAL) + '/', config['host'] + ':' + stage + '/'],
                   check=True, timeout=3600, env=env)
    proof = remote(config, dict(mode='verify', **payload), timeout=900)
    assert proof['status'] == 'bundle_published_and_reverified'
    assert nas_publish.inventory(LOCAL) == files
    proof.update(elapsed_s=time.monotonic() - started, verified_unix=time.time(), manifest_id=manifest_id,
                 publisher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic(REPORTS / 'final_bundle_receipt.json', proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
