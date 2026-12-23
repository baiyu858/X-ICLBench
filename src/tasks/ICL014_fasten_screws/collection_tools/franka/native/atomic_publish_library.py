#!/usr/bin/env python3
"""Publish one accepted ICL053 episode over the established NAS tunnel."""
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
NAS_TASK = '/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws'
POLICY = Path('/autodl-fs/data/ouziyi/collection_runs/nas_direct_20261116/policy.json')
RECEIPTS = Path('@TASK_ROOT@/reports/nas_uploads')

REMOTE = r'''
import ctypes,fcntl,hashlib,json,os,pathlib,re,stat,sys
x=json.load(sys.stdin);root=pathlib.Path(x['root'])
expected=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws')
assert root==expected
assert x.get('split') in ('clean','hard') and re.fullmatch(r'episode[0-9]{3}',x.get('name',''))
for p in (pathlib.Path('/nas/ouziyi/datasets/sim_franka'),root):
 assert not p.is_symlink(),str(p)
if x['mode']=='preflight':
 assert root.is_dir() and os.access(root,os.W_OK)
 st=os.statvfs(root);print(json.dumps({'root':str(root),'writable':True,'free_bytes':st.f_bavail*st.f_frsize,'free_inodes':st.f_favail}));sys.exit()
split=root/x['split'];final=split/x['name']
incoming=root/'.incoming_direct';stage=incoming/x['split']/x['name']/x['manifest_id']
assert re.fullmatch(r'[0-9a-f]{64}',x['manifest_id'])
assert not any(p.is_symlink() for p in (split,incoming,stage.parent,stage))
def tree(p,sync=False):
 from concurrent.futures import ThreadPoolExecutor
 def hash_file(path,name,size):
  h=hashlib.sha256();count=0
  with open(path,'rb') as stream:
   for data in iter(lambda:stream.read(8*1024**2),b''):h.update(data);count+=len(data)
   if sync:os.fsync(stream.fileno())
  assert count==size,'Payload size changed during hash'
  return name,{'size':size,'sha256':h.hexdigest()}
 out={};pending=[(p,'')];futures=[]
 with ThreadPoolExecutor(max_workers=4) as executor:
  while pending:
   directory,prefix=pending.pop()
   with os.scandir(directory) as entries:
    for entry in entries:
     info=entry.stat(follow_symlinks=False);name=prefix+entry.name
     assert not stat.S_ISLNK(info.st_mode),entry.path
     if stat.S_ISDIR(info.st_mode):pending.append((pathlib.Path(entry.path),name+'/'));continue
     assert stat.S_ISREG(info.st_mode),entry.path
     futures.append(executor.submit(hash_file,entry.path,name,info.st_size))
  for future in futures:
   name,info=future.result();out[name]=info
 return out
if x['mode']=='prepare':
 split.mkdir(parents=True,exist_ok=True)
 if final.exists():
  assert not final.is_symlink()
  actual=tree(final)
  if actual!=x['files']:raise FileExistsError('Existing final manifest conflicts; refusing overwrite '+str(final))
  result=json.loads((final/'result.json').read_text());assert result.get('accepted') is True and result.get('status')=='completed'
  print(json.dumps({'already_published':True,'destination':str(final),'file_count':len(actual),'total_bytes':sum(v['size'] for v in actual.values()),'sha256_verified':True}));sys.exit()
 incoming.mkdir(exist_ok=True);(incoming/x['split']).mkdir(exist_ok=True)
 (incoming/x['split']/x['name']).mkdir(exist_ok=True)
 stage.mkdir(exist_ok=True)
 print(json.dumps({'stage':str(stage),'destination':str(final)}));sys.exit()
assert x['mode']=='verify'
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if final.exists():
  assert not final.is_symlink()
  actual=tree(final)
  if actual!=x['files']:raise FileExistsError('Existing final manifest conflicts; refusing overwrite '+str(final))
  result=json.loads((final/'result.json').read_text());assert result.get('accepted') is True and result.get('status')=='completed'
  print(json.dumps({'destination':str(final),'file_count':len(actual),'total_bytes':sum(v['size'] for v in actual.values()),'sha256_verified':True,'already_published':True}));sys.exit()
 assert stage.is_dir() and not stage.is_symlink()
 actual=tree(stage,sync=True)
 if actual!=x['files']:raise RuntimeError('NAS manifest mismatch; staged payload retained')
 result=json.loads((stage/'result.json').read_text())
 assert result.get('accepted') is True and result.get('status')=='completed'
 for b,ds,fs in os.walk(stage):
  fd=os.open(b,os.O_DIRECTORY)
  try:os.fsync(fd)
  finally:os.close(fd)
 libc=ctypes.CDLL(None,use_errno=True)
 rc=libc.renameat2(-100,os.fsencode(stage),-100,os.fsencode(final),1)
 if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 fd=os.open(split,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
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
 env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
 for attempt in range(3):
  began=time.monotonic()
  p=subprocess.run(command+[c['host'],'python3 -c '+shlex.quote(REMOTE)],
                   input=json.dumps(dict(root=c['destination'],**payload)),text=True,
                   capture_output=True,timeout=timeout,env=env)
  c.setdefault('_remote_attempts',[]).append({'mode':payload.get('mode'),'attempt':attempt+1,'elapsed_s':time.monotonic()-began,'returncode':p.returncode,'error_tail':p.stderr[-600:]})
  if not p.returncode:return json.loads(p.stdout)
  if p.returncode not in (20,255,137,143,-9,-15) or attempt==2:
   raise RuntimeError('NAS mode='+str(payload.get('mode'))+' exited returncode='+str(p.returncode)+': '+(p.stderr[-3000:] or p.stdout[-3000:] or 'no stdout/stderr'))
  time.sleep(2)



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
 preflight=remote(c,{'mode':'preflight','split':args.split,'name':name},timeout=30)
 if preflight.get('root')!=NAS_TASK or preflight.get('writable') is not True:
  raise RuntimeError('NAS target preflight failed')
 phase['nas_preflight_s']=time.monotonic()-tick
 tick=time.monotonic()
 allocation={'mode':'prepare','split':args.split,'name':name,'manifest_id':manifest_id,'files':files}
 prepared=remote(c,allocation)
 phase['nas_prepare_s']=time.monotonic()-tick
 destination=prepared['destination']
 if prepared.get('already_published'):
  proof=prepared;phase['resumed_already_published']=True
 else:
  stage=prepared['stage'];destination=prepared['destination']
  if Path(stage).name!=manifest_id or destination!=f'{NAS_TASK}/{args.split}/{name}':
   raise RuntimeError('NAS prepare returned an unexpected destination')
  ssh=['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],
       '-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes',
       '-o','ConnectTimeout=8','-o','ConnectionAttempts=1','-o','ServerAliveInterval=15',
       '-o','ServerAliveCountMax=3','-o','HostKeyAlias='+c['host_key_alias']]
  rsync_env=os.environ.copy();rsync_env.pop('LD_LIBRARY_PATH',None)
  tick=time.monotonic();transfer_attempts=[]
  for transfer_number in range(3):
   attempt_started=time.monotonic()
   transfer=subprocess.run(['rsync','-rt','--append-verify','--partial','--protect-args',
                  '--info=progress2,stats2','--timeout=90','-e',shlex.join(ssh),
                  str(source)+'/',c['host']+':'+stage+'/'],
                 timeout=7200,capture_output=True,text=True,env=rsync_env)
   transfer_attempts.append({'attempt':transfer_number+1,'elapsed_s':time.monotonic()-attempt_started,
                             'returncode':transfer.returncode,'error_tail':transfer.stderr[-600:]})
   if not transfer.returncode:break
   if transfer.returncode not in (10,12,20,30,35,255,-9,-15) or transfer_number==2:break
   time.sleep(2)
  phase['rsync_attempts']=transfer_attempts
  phase['rsync_transfer_s']=time.monotonic()-tick
  if transfer.returncode:
   RECEIPTS.mkdir(parents=True,exist_ok=True)
   (RECEIPTS/f'{args.split}_{name}.transfer_failure.json').write_text(json.dumps({'time':time.time(),'stage':stage,'attempts':transfer_attempts,'stdout_tail':transfer.stdout[-2000:],'stderr_tail':transfer.stderr[-2000:]},indent=2)+'\n')
   raise RuntimeError('rsync upload failed: returncode='+str(transfer.returncode)+': '+(transfer.stderr[-3000:] or transfer.stdout[-3000:]))
  payload_match=re.search(r'Literal data: ([0-9,]+) bytes',transfer.stdout)
  payload_bytes=int(payload_match.group(1).replace(',','')) if payload_match else sum(v['size'] for v in files.values())
  phase['rsync_payload_bytes']=payload_bytes
  phase['rsync_speed_basis']='successful attempt literal bytes / successful attempt wall time; reused prefixes excluded; failures separately recorded'
  phase['rsync_mib_per_s']=round(payload_bytes/2**20/transfer_attempts[-1]['elapsed_s'],3)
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
 phase['remote_attempts']=c.get('_remote_attempts',[])
 receipt={'status':'verified','task':'ICL014_fasten_screws','split':args.split,
          'episode':name,'source_episode':source_episode,'local_path':str(source),
          'nas_path':destination,'manifest_id':manifest_id,'manifest':files,
          'file_count':proof['file_count'],'total_bytes':proof['total_bytes'],
          'elapsed_s':time.monotonic()-start,'phase_timing_s':phase,'verified_unix':time.time(),
          'transport':'established reverse-SSH rsync; NAS-side SHA256; atomic no-overwrite publish'}
 RECEIPTS.mkdir(parents=True,exist_ok=True)
 receipt_path=RECEIPTS/f'{args.split}_{name}.json'
 receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
 if args.cleanup_local:
  tick=time.monotonic()
  attempt=accepted_attempt(source_episode,args.episode)
  shutil.rmtree(source);shutil.rmtree(attempt)
  receipt['local_cleanup']={'delivery':str(source),'attempt':str(attempt),'completed':True,
                           'elapsed_s':time.monotonic()-tick}
  receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps({key:receipt[key] for key in ('status','split','episode','source_episode',
       'nas_path','file_count','total_bytes','elapsed_s','phase_timing_s')},indent=2),flush=True)


if __name__=='__main__':main()
