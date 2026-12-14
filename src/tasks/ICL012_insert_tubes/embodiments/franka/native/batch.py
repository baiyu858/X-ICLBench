"""One serial control entry: collect -> validate -> publish -> verify -> cleanup."""
import argparse,fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/'code'))
from client import execute
from guard import atomic,resources
from lifecycle import cleanup_verified,cleanup_failed

def snapshot(phase,case=None,**kw):
 receipts=[]
 for p in (R/'reports/nas_uploads').glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status')=='verified':receipts.append({'case':d['source_episode'],'output':d['split']+'/'+d['episode'],'nas_path':d['nas_path'],'nas_verified':True,'local_cleaned':d.get('local_cleanup',{}).get('completed',False),'duration_s':json.loads((R/'reports/delivered'/d['split']/d['episode']/'result.json').read_text()).get('video_duration_s') if (R/'reports/delivered'/d['split']/d['episode']/'result.json').exists() else None})
 state={'phase':phase,'case':case,'nas_verified_count':len(receipts),'remaining_count':150-len(receipts),'episodes':receipts,'resources':resources(),'controller_pid':os.getpid(),'updated_at':time.time(),**kw}
 atomic(R/'reports/batch_progress.json',state)
 atomic(R/'reports/delivered_index.json',{'episodes':receipts,'nas_verified_count':len(receipts),'updated_at':time.time()})
 return state

def admission():
 res=resources();assert res['system']['free_bytes']>=4*2**30,res
 assert res['data']['free_bytes']>=5.5*2**30,res
 assert res['fs']['free_inodes']>=5000,res
 worker=json.loads((R/'runtime/worker.json').read_text());assert not worker['poisoned'],worker
 atomic(R/'reports/last_handoff_resources.json',{'time':time.time(),'resources':res,'worker':worker})

def offline(script,*args):
 p=subprocess.run(['bash',str(R/'code/usd_python.sh'),str(R/'code'/script),*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 if p.returncode:raise RuntimeError(script+' failed: '+p.stdout[-3500:])
 return p.stdout

def one(case):
 effective=json.loads((R/'inputs/franka'/case/'effective_scene.json').read_text());split,name=effective['output_relpath'].split('/')
 receipt=R/'reports/nas_uploads'/f'{split}_{name}.json'
 if receipt.exists() and json.loads(receipt.read_text()).get('status')=='verified':cleanup_verified(split,name);return True
 local=R/split/name
 timing={};began=time.monotonic()
 if not local.exists():
  admission();before=set((R/'attempts').iterdir());snapshot('collecting',case)
  atomic(R/'runtime/selected_case.json',{'case':case})
  t=time.monotonic();command=execute((R/'code/run_case.py').read_text());timing['capture_wall_s']=time.monotonic()-t
  after=[p for p in (R/'attempts').iterdir() if p not in before];assert len(after)<=1,after
  attempt=after[0] if after else None
  if command['status']!='ok':
   failure={'case':case,'receipt':command,'attempt':str(attempt) if attempt else None,'time':time.time(),'code_policy_sha256':__import__('hashlib').sha256((R/'code/strategy.py').read_bytes()).hexdigest()}
   atomic(R/'reports/failures'/case.replace('/','__'),failure)
   if attempt and (attempt/'result.json').exists():
    result=json.loads((attempt/'result.json').read_text())
    if result.get('status')=='failed':cleanup_failed(attempt,command.get('error'))
   if attempt is None or not (attempt/'result.json').exists():raise RuntimeError('Scene setup failed; stop queue: '+command.get('error',''))
   if json.loads((R/'runtime/worker.json').read_text())['poisoned']:raise RuntimeError('Poisoned worker; stopped serial queue')
   error=command.get('error','')
   if any(x in error for x in ['Resource guard','CUDA','AssertionError','assert','NotImplementedError','ModuleNotFoundError']):raise RuntimeError(error)
   snapshot('source_requires_analysis',case,failure=failure);return False
  assert attempt is not None
  snapshot('validating',case,attempt=str(attempt));t=time.monotonic()
  try:offline('finalize.py',attempt)
  except Exception as e:
   result=json.loads((attempt/'result.json').read_text());result.update(status='failed',error={'error':repr(e),'stage':'independent_validation'});atomic(attempt/'result.json',result)
   atomic(R/'reports/failures'/case.replace('/','__'),{'case':case,'attempt':str(attempt),'error':repr(e),'time':time.time()})
   cleanup_failed(attempt,repr(e));snapshot('source_requires_analysis',case,error=repr(e));return False
  timing['validation_wall_s']=time.monotonic()-t
 snapshot('nas_uploading',case);t=time.monotonic()
 # Any NAS exception stops the queue and retains the sole local success.
 transfer=subprocess.run([sys.executable,str(R/'code/nas_publish.py'),split,str(int(name.removeprefix('episode')))],capture_output=True,text=True)
 (R/'logs'/f'upload_{split}_{name}.log').write_text(transfer.stdout+'\n'+transfer.stderr)
 if transfer.returncode:raise RuntimeError('NAS publication failed; local payload retained: '+transfer.stderr[-2000:])
 timing['upload_verify_wall_s']=time.monotonic()-t
 snapshot('local_cleanup',case);t=time.monotonic();cleanup_verified(split,name);timing['cleanup_wall_s']=time.monotonic()-t
 timing['total_wall_s']=time.monotonic()-began
 atomic(R/'reports/timing'/f'{split}_{name}.json',timing)
 snapshot('episode_closed',case,timing=timing)
 print('CLOSED',case,json.dumps(timing),flush=True)
 return True

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='*');args=parser.parse_args()
 for name in ['failures','timing']: (R/'reports'/name).mkdir(exist_ok=True)
 with (R/'runtime/batch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  atomic(R/'runtime/batch_worker.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'time':time.time(),'status':'running'})
  rows=json.loads((R/'inputs/franka/manifest.json').read_text())['records']
  if not args.cases:
   assert json.loads((R/'reports/scene_switch_qualification.json').read_text())['passed']
  delivered={json.loads(p.read_text()).get('source_episode') for p in (R/'reports/nas_uploads').glob('*.json') if json.loads(p.read_text()).get('status')=='verified'}
  unresolved=[json.loads(p.read_text())['case'] for p in (R/'reports/failures').glob('*') if p.is_file() and json.loads(p.read_text()).get('case') not in delivered]
  priority=list(dict.fromkeys(unresolved+['hard/episode000','hard/episode050','clean/episode_002','clean/episode_003']))
  cases=args.cases or priority+[x['case'] for x in rows if x['case'] not in priority]
  if not args.cases:assert len(cases)==len(set(cases))==150
  atomic(R/'runtime/full_queue.json',{'cases':cases,'total':len(cases),'created_at':time.time(),'control_pid':os.getpid()})
  failed=[]
  try:
   for case in cases:
    if (R/'runtime/STOP_AFTER_EPISODE').exists():snapshot('controlled_episode_handoff',case);return
    hold_file=R/'runtime/source_holds.json'
    holds=json.loads(hold_file.read_text()) if hold_file.exists() else {}
    if case in holds:
     failed.append(case);snapshot('source_held_for_diagnosis',case,reason=holds[case]);continue
    if not one(case):failed.append(case)
   state=snapshot('complete' if not failed and not args.cases else 'remaining_sources_require_analysis' if failed else 'selected_queue_finished',failed_sources=failed)
   print('QUEUE_DONE',state['nas_verified_count'],'failed',failed,flush=True)
  except BaseException as e:
   previous=json.loads((R/'reports/batch_progress.json').read_text())
   snapshot('paused_on_error',previous.get('case'),failed_phase=previous.get('phase'),error=repr(e),traceback=traceback.format_exc());raise
  finally:
   atomic(R/'runtime/batch_worker.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'time':time.time(),'status':'exited'})
if __name__=='__main__':main()
