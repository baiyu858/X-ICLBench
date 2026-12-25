#!/usr/bin/env python3
"""Publish one accepted ICL012 episode over the established NAS tunnel."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

TASK = Path('@TASK_ROOT@')
NAS_TASK = '/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes'
POLICY = Path('/autodl-fs/data/ouziyi/collection_runs/nas_direct_20261116/policy.json')
RECEIPTS = Path('@TASK_ROOT@/reports/nas_uploads')

def multiplex_options():
 # Reuse this task's authenticated tunnel connection across metadata,
 # transfer and verification commands; socket is on the data disk.
 socket=RECEIPTS.parent.parent/'runtime/nas_mux.sock'
 return ['-o','ControlMaster=auto','-o','ControlPersist=900','-o','ControlPath='+str(socket)]

REMOTE = r'''
import ctypes,fcntl,hashlib,json,os,pathlib,re,stat,sys
x=json.load(sys.stdin);root=pathlib.Path(x['root'])
expected=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes')
assert root==expected
assert x.get('split') in ('clean','hard') and re.fullmatch(r'episode[0-9]{3}',x.get('name',''))
for p in (pathlib.Path('/nas/ouziyi/datasets/sim_franka'),root):
 assert not p.is_symlink(),str(p)
if x['mode']=='preflight':
 root.mkdir(exist_ok=True)
 assert root.is_dir() and os.access(root,os.W_OK)
 print(json.dumps({'root':str(root),'writable':True}));sys.exit()
split=root/x['split'];final=split/x['name']
incoming=root/'.incoming_direct';stage=incoming/x['split']/x['name']/x['manifest_id']
assert re.fullmatch(r'[0-9a-f]{64}',x['manifest_id'])
assert not any(p.is_symlink() for p in (split,incoming,stage.parent,stage))
def tree(p):
 out={}
 for b,ds,fs in os.walk(p,followlinks=False):
  for n in ds+fs:assert not (pathlib.Path(b)/n).is_symlink()
  for n in sorted(fs):
   q=pathlib.Path(b)/n;assert stat.S_ISREG(q.stat().st_mode)
   h=hashlib.sha256()
   with q.open('rb') as f:
    for data in iter(lambda:f.read(8*1024**2),b''):h.update(data)
   out[str(q.relative_to(p))]={'size':q.stat().st_size,'sha256':h.hexdigest()}
 return out
if x['mode']=='existing':
 if not final.is_dir():
  print(json.dumps({'exists':False}));sys.exit()
 assert not final.is_symlink()
 actual=tree(final);assert actual==x['files'],'Existing NAS delivery differs; retain local payload'
 print(json.dumps({'exists':True,'destination':str(final),'file_count':len(actual),'total_bytes':sum(v['size'] for v in actual.values()),'sha256_verified':True}));sys.exit()
if x['mode']=='prepare':
 split.mkdir(parents=True,exist_ok=True)
 if final.exists():raise FileExistsError('Refusing to overwrite '+str(final))
 incoming.mkdir(exist_ok=True);(incoming/x['split']).mkdir(exist_ok=True)
 (incoming/x['split']/x['name']).mkdir(exist_ok=True)
 stage.mkdir(exist_ok=True)
 print(json.dumps({'stage':str(stage),'destination':str(final)}));sys.exit()
assert x['mode']=='verify'
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if final.exists():raise FileExistsError('Refusing to overwrite '+str(final))
 assert stage.is_dir() and not stage.is_symlink()
 actual=tree(stage)
 if actual!=x['files']:raise RuntimeError('NAS manifest mismatch; staged payload retained')
 result=json.loads((stage/'result.json').read_text())
 assert result.get('accepted') is True and result.get('status')=='completed'
 for b,ds,fs in os.walk(stage):
  for n in fs:
   fd=os.open(os.path.join(b,n),os.O_RDONLY)
   try:os.fsync(fd)
   finally:os.close(fd)
  fd=os.open(b,os.O_DIRECTORY)
  try:os.fsync(fd)
  finally:os.close(fd)
 libc=ctypes.CDLL(None,use_errno=True)
 rc=libc.renameat2(-100,os.fsencode(stage),-100,os.fsencode(final),1)
 if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 fd=os.open(split,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
 assert tree(final)==x['files'],'Published NAS recheck mismatch; retain local payload'
 print(json.dumps({'destination':str(final),'file_count':len(actual),
  'total_bytes':sum(v['size'] for v in actual.values()),'sha256_verified':True}))
'''


def sink_config():
 policy=json.loads(POLICY.read_text())
 if (not policy.get('enabled') or policy.get('host')!='ouziyi@127.0.0.1'
         or policy.get('port')!=2222 or policy.get('host_key_alias')!='zyserver-nas'):
  raise RuntimeError('Established NAS tunnel policy changed; refusing publication')
 return {'host':policy['host'],'port':policy['port'],
         'identity_file':policy['identity_file'],
         'host_key_alias':policy['host_key_alias'],'destination':NAS_TASK}


def remote(c, payload, timeout=600):
 command=['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],
          '-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
          '-o','ConnectTimeout=8','-o','ConnectionAttempts=1','-o','ServerAliveInterval=15',
          '-o','ServerAliveCountMax=3','-o','HostKeyAlias='+c['host_key_alias']]
 command+=multiplex_options()
 env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
 try:
  p=subprocess.run(command+[c['host'],'python3 -c '+shlex.quote(REMOTE)],
                   input=json.dumps(dict(root=c['destination'],**payload)),text=True,
                   capture_output=True,timeout=timeout,env=env)
 except subprocess.TimeoutExpired:
  raise RuntimeError(f"NAS {payload['mode']} timed out after {timeout}s; local payload retained") from None
 if p.returncode:
  raise RuntimeError(p.stderr[-3000:] or p.stdout[-3000:])
 return json.loads(p.stdout)


def inventory(directory):
 out={}
 for base,dirs,files in os.walk(directory,followlinks=False):
  for name in dirs+files:
   if (Path(base)/name).is_symlink():raise RuntimeError('Symlink in episode: '+str(Path(base)/name))
  for name in sorted(files):
   path=Path(base)/name;info=path.stat()
   if not stat.S_ISREG(info.st_mode):raise RuntimeError('Non-regular episode file: '+str(path))
   sha=hashlib.sha256()
   with path.open('rb') as stream:
    for chunk in iter(lambda:stream.read(8*1024**2),b''):sha.update(chunk)
   if path.stat().st_size!=info.st_size:raise RuntimeError('Episode changed while hashing')
   out[path.relative_to(directory).as_posix()]={'size':info.st_size,'sha256':sha.hexdigest()}
 return out


def accepted_attempt(source_episode, episode_id):
 matches=[]
 for result_path in (TASK/'attempts').glob('*/result.json'):
  try:r=json.loads(result_path.read_text())
  except (OSError,ValueError):continue
  if r.get('accepted') and r.get('source_episode')==source_episode and int(r.get('episode_id',-1))==episode_id:
   matches.append(result_path.parent)
 if len(matches)!=1:raise RuntimeError(f'Expected one accepted attempt, found {len(matches)}')
 return matches[0]


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('split',choices=('clean','hard'));parser.add_argument('episode',type=int)
 parser.add_argument('--cleanup-local',action='store_true');args=parser.parse_args()
 name=f'episode{args.episode:03d}';source=TASK/args.split/name
 if source.is_symlink() or not source.is_dir():raise RuntimeError('Missing or unsafe local episode: '+str(source))
 result=json.loads((source/'result.json').read_text())
 if result.get('accepted') is not True or result.get('status')!='completed':
  raise RuntimeError('Episode has not passed acceptance')
 if args.split=='clean' and args.episode==0 and result.get('human_review')!='passed':
  raise RuntimeError('First pilot awaits explicit user review before NAS publication or cleanup')
 source_episode=result.get('source_episode')
 if not isinstance(source_episode,str) or not source_episode.startswith(args.split+'/'):
  raise RuntimeError('Source split does not match publication split')
 start=time.monotonic();c=sink_config()
 phase={}
 tick=time.monotonic()
 files=inventory(source)
 phase['local_inventory_s']=time.monotonic()-tick
 if 'result.json' not in files:raise RuntimeError('Episode manifest lacks result.json')
 manifest_id=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
 tick=time.monotonic()
 preflight=remote(c,{'mode':'preflight','split':args.split,'name':name},timeout=120)
 if preflight.get('root')!=NAS_TASK or preflight.get('writable') is not True:
  raise RuntimeError('NAS target preflight failed')
 phase['nas_preflight_s']=time.monotonic()-tick
 tick=time.monotonic()
 existing=remote(c,{'mode':'existing','split':args.split,'name':name,'manifest_id':manifest_id,'files':files},timeout=600)
 if existing.get('exists'):
  RECEIPTS.mkdir(parents=True,exist_ok=True)
  receipt={'status':'verified','task':'ICL012_insert_tubes','split':args.split,'episode':name,'source_episode':source_episode,'local_path':str(source),'nas_path':existing['destination'],'manifest_id':manifest_id,'manifest':files,'file_count':existing['file_count'],'total_bytes':existing['total_bytes'],'verified_unix':time.time(),'recovered_existing':True}
  (RECEIPTS/f'{args.split}_{name}.json').write_text(json.dumps(receipt,indent=2))
  print(json.dumps({'status':'verified','recovered_existing':True,'destination':existing['destination']}));return
 allocation={'mode':'prepare','split':args.split,'name':name,'manifest_id':manifest_id}
 prepared=remote(c,allocation)
 phase['nas_prepare_s']=time.monotonic()-tick
 stage=prepared['stage'];destination=prepared['destination']
 if Path(stage).name!=manifest_id or destination!=f'{NAS_TASK}/{args.split}/{name}':
  raise RuntimeError('NAS prepare returned an unexpected destination')
 ssh=['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],
      '-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
      '-o','ConnectTimeout=8','-o','ConnectionAttempts=1','-o','ServerAliveInterval=15',
      '-o','ServerAliveCountMax=3','-o','HostKeyAlias='+c['host_key_alias']]
 ssh+=multiplex_options()
 rsync_env=os.environ.copy();rsync_env.pop('LD_LIBRARY_PATH',None)
 tick=time.monotonic()
 transfer=subprocess.run(['rsync','-rt','--whole-file','--partial','--protect-args',
                 '--info=progress2,stats2','--timeout=90','-e',shlex.join(ssh),
                 str(source)+'/',c['host']+':'+stage+'/'],
                timeout=7200,capture_output=True,text=True,env=rsync_env)
 phase['rsync_transfer_s']=time.monotonic()-tick
 if transfer.returncode:
  raise RuntimeError('rsync upload failed: '+(transfer.stderr[-3000:] or transfer.stdout[-3000:]))
 phase['rsync_mib_per_s']=round(sum(v['size'] for v in files.values())/2**20/phase['rsync_transfer_s'],3)
 phase['rsync_report_tail']=(transfer.stderr+'\n'+transfer.stdout)[-3000:]
 tick=time.monotonic()
 proof=remote(c,{'mode':'verify','split':args.split,'name':name,
                 'manifest_id':manifest_id,'files':files},timeout=3600)
 phase['nas_verify_s']=time.monotonic()-tick
 if proof.get('destination')!=destination or proof.get('sha256_verified') is not True:
  raise RuntimeError('NAS verify returned a mismatched publication proof')
 tick=time.monotonic()
 if inventory(source)!=files:raise RuntimeError('Local episode changed during NAS publication')
 phase['local_recheck_s']=time.monotonic()-tick
 receipt={'status':'verified','task':'ICL012_insert_tubes','split':args.split,
          'episode':name,'source_episode':source_episode,'local_path':str(source),
          'nas_path':destination,'manifest_id':manifest_id,'manifest':files,
          'file_count':proof['file_count'],'total_bytes':proof['total_bytes'],
          'elapsed_s':time.monotonic()-start,'phase_timing_s':phase,'verified_unix':time.time(),
          'ssh_connection_reuse':'task-local ControlMaster, 900s idle persistence',
          'publisher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'transport':'established reverse-SSH rsync; NAS-side SHA256; atomic no-overwrite publish'}
 RECEIPTS.mkdir(parents=True,exist_ok=True)
 receipt_path=RECEIPTS/f'{args.split}_{name}.json'
 receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
 if args.cleanup_local:
  tick=time.monotonic()
  actual=source.resolve();expected=Path('@TASK_ROOT@')/args.split/name
  assert actual==expected and not actual.is_symlink()
  # Refuse deletion if any live process still has a descriptor in this delivery.
  for proc in Path('/proc').glob('[0-9]*'):
   try:
    for fd in (proc/'fd').iterdir():
     try:
      linked=Path(os.readlink(fd))
      if linked.is_absolute() and linked.is_relative_to(actual):raise RuntimeError('Active descriptor protects delivery: '+str(fd))
     except FileNotFoundError:pass
   except (FileNotFoundError,ProcessLookupError):pass
  shutil.rmtree(actual)
  receipt['local_cleanup']={'delivery':str(source),'attempt':'original attempt renamed to delivery; no duplicate','completed':True,
                           'elapsed_s':time.monotonic()-tick}
  receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps({key:receipt[key] for key in ('status','split','episode','source_episode',
       'nas_path','file_count','total_bytes','elapsed_s','phase_timing_s')},indent=2),flush=True)


if __name__=='__main__':main()
