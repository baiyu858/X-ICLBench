"""One lock, resident Kit process and at most one active scene for ICL005."""
import fcntl,importlib,json,os,sys,time,traceback,uuid
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime'
lock=(R/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
token=uuid.uuid4().hex;start_ticks=Path('/proc/self/stat').read_text().split()[21]
sys.path[:0]=[str(T/'code'),'/autodl-fs/data/kangning']
def save(name,d):
 p=R/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,default=str)+'\n');q.replace(p)
def status(state,**kw):save('worker.json',dict(state=state,pid=os.getpid(),start_ticks=start_ticks,token=token,updated=time.time(),**kw))
status('launching');began=time.monotonic()
from icl005_launch import launch_app
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ['ICL005_GPU']),R/'kit.log')
import run_icl005
run_icl005.RESIDENT_APP=app
status('ready',launch_s=time.monotonic()-began)
poisoned=False
while app.is_running():
 request=R/'request.json'
 if not request.exists():time.sleep(.2);continue
 job=json.loads(request.read_text());request.unlink();began=time.monotonic();status('busy',request=job)
 try:
  if job['token']!=token:raise ValueError('Stale worker token')
  if poisoned:raise RuntimeError('Resident GPU context unhealthy; rebuild required')
  if job['op']=='collect':
   policy=json.loads((T/'configs/execution_policy.json').read_text());assert policy['missing_only'] and not policy['existing_repair_allowed']
   split,number=job['case'].split(':')
   row=next(r for r in json.loads((T/'reports/source_output_mapping.json').read_text())['rows'] if r['output_episode']==split+f'/episode_{int(number):03d}')
   assert row['action']=='collect_missing' and row['existing_path'] is None,'Existing NAS outputs must never be recollected'
   for name in list(sys.modules):
    if name.startswith('icl005_') and name not in ('icl005_launch','icl005_gpu'):importlib.reload(sys.modules[name])
   importlib.reload(run_icl005);run_icl005.RESIDENT_APP=app
   sys.argv=['ICL005','--gpu',os.environ['ICL005_GPU'],'--plan',str(T/'configs/plan.json'),'--case',job['case'],'--out',str(Path(os.environ['ICL005_ATTEMPTS'])/job['attempt'])]
   result={'returncode':run_icl005.main()}
  else:raise ValueError('Unsupported request')
  receipt=dict(status='ok',result=result)
 except BaseException as exc:
  trace=traceback.format_exc();print(trace,flush=True);receipt=dict(status='error',error=repr(exc),traceback=trace)
  if any(v in trace for v in ('CUDA error','device-side assert','Failed to create GPU','illegal memory access')):poisoned=True
 receipt.update(request_id=job['request_id'],pid=os.getpid(),token=token,elapsed_s=time.monotonic()-began)
 save('receipt.json',receipt);status('poisoned' if poisoned else 'ready',last_request=job['request_id']);print(json.dumps(receipt),flush=True)
