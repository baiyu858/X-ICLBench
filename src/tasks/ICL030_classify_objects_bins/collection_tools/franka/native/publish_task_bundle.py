"""Publish the fixed ICL030 task bundle; keep stage on failure."""
import hashlib, importlib.util, json, os, shlex, subprocess, time
from pathlib import Path

TASK=Path(__file__).resolve().parents[1]
STAGE=TASK/'runtime/delivery_staging'
NAMES={'shared_assets.tar.gz','task_reproduction.tar.gz','DELIVERY.json',
       'source_output_mapping.json','final_delivery_audit.json','README.txt',
       'ICL030_delivery_retrospective.txt','SHA256SUMS.json'}
assert {p.name for p in STAGE.iterdir() if p.name in NAMES}==NAMES
files={}
for name in sorted(NAMES):
    p=STAGE/name; assert p.is_file() and not p.is_symlink()
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    files[name]={'size':p.stat().st_size,'sha256':digest}
manifest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
from publish_episode import SSH,HOST
c={'host':HOST,'transport':'Pinned NAS SSH connection reused from task publisher'}
ssh=SSH
env=os.environ.copy(); env.pop('LD_LIBRARY_PATH',None)
REMOTE=r'''
import ctypes,fcntl,hashlib,json,os,pathlib,re,sys,time
x=json.load(sys.stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL030_classify_objects_bins')
allowed={'shared_assets.tar.gz','task_reproduction.tar.gz','DELIVERY.json','source_output_mapping.json','final_delivery_audit.json','README.txt','ICL030_delivery_retrospective.txt','SHA256SUMS.json'}
assert set(x['files'])==allowed and re.fullmatch('[a-f0-9]{64}',x['manifest'])
assert root.is_dir() and not root.is_symlink()
stage=root/'.task_bundle_incoming'/x['manifest']
def check(p,name):
 assert p.is_file() and not p.is_symlink(),str(p)
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(8*1024**2),b''):h.update(data)
 assert {'size':p.stat().st_size,'sha256':h.hexdigest()}==x['files'][name],str(p)
 return (p.stat().st_dev,p.stat().st_ino)
if x['mode']=='prepare':
 stage.mkdir(parents=True,exist_ok=True)
 for name in allowed:
  if (root/name).exists():check(root/name,name)
 print(json.dumps({'stage':str(stage)}));sys.exit()
assert x['mode']=='verify'
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 verified={name:check(stage/name,name) for name in allowed}
 # DELIVERY.json is the final commit marker. Existing identical files are safe
 # recovery; a different existing file is never overwritten.
 order=sorted(allowed-{'DELIVERY.json'})+['DELIVERY.json']
 libc=ctypes.CDLL(None,use_errno=True)
 for name in order:
  p=stage/name; final=root/name
  fd=os.open(p,os.O_RDONLY)
  try:os.fsync(fd)
  finally:os.close(fd)
  if final.exists():check(final,name);p.unlink()
  else:
   rc=libc.renameat2(-100,os.fsencode(p),-100,os.fsencode(final),1)
   if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
   assert (final.stat().st_dev,final.stat().st_ino)==verified[name],name
 fd=os.open(root,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
 stage.rmdir()
 for name in allowed:check(root/name,name)
 print(json.dumps({'post_publish_full_sha256':True,'verified':True,'manifest':x['manifest'],'file_count':len(allowed),'bytes':sum(v['size'] for v in x['files'].values()),'root':str(root),'checked_at':time.time()}))
'''
def remote(mode):
    r=subprocess.run(ssh+[c['host'],'python3 -c '+shlex.quote(REMOTE)],
        input=json.dumps({'mode':mode,'manifest':manifest,'files':files}),
        capture_output=True,text=True,timeout=900,env=env)
    if r.returncode:raise RuntimeError('Task bundle '+mode+' failed: '+r.stderr[-2000:])
    return json.loads(r.stdout)
began=time.monotonic(); prepared=remote('prepare')
assert prepared['stage'].endswith('/'+manifest)
args=['rsync','-rt','--append-verify','--partial','--protect-args','--timeout=90',
      '--info=stats2','-e',shlex.join(ssh)]
args += [str(STAGE/name) for name in sorted(NAMES)]
args += [c['host']+':'+prepared['stage']+'/']
transfer_start=time.monotonic()
r=subprocess.run(args,capture_output=True,text=True,timeout=7200,env=env)
if r.returncode:raise RuntimeError('Task bundle rsync failed; stage retained: '+r.stderr[-2000:])
transfer_s=time.monotonic()-transfer_start; proof=remote('verify')
assert proof['verified'] and proof['manifest']==manifest
receipt={**proof,'files':files,'transfer_s':transfer_s,'elapsed_s':time.monotonic()-began,
         'transport':c.get('transport','Original pinned NAS reverse SSH with persistent task connection'),
         'rsync_report_tail':r.stdout[-1800:]}
receipt_path=TASK/'reports/task_bundle_publication.json'
receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
for name in NAMES:
    p=STAGE/name
    assert p.is_file() and not p.is_symlink() and p.stat().st_nlink==1
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==files[name]['sha256']
    p.unlink()
receipt['local_staging_cleaned']=True
receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k not in ('files','rsync_report_tail')}))
