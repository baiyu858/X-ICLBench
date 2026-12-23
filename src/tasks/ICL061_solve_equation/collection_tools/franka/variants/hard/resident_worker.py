import os,sys,time,json,uuid,fcntl,traceback
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=B/'runtime'
lock=(R/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
TOKEN=uuid.uuid4().hex;START=Path('/proc/self/stat').read_text().split()[21]
def save(name,d):
 p=R/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,default=str));os.replace(tmp,p)
def status(state,**kw):save('worker.json',dict(pid=os.getpid(),start_ticks=START,token=TOKEN,status=state,updated=time.time(),**kw))
status('ready_no_scene')
import icl061_demo as collect
while True:
 request=R/'request.json'
 if not request.exists():time.sleep(.2);continue
 data=json.loads(request.read_text());request.unlink();start=time.monotonic();status('busy',request=data)
 try:
  if data['token']!=TOKEN:raise RuntimeError('Stale worker generation')
  if data['op']=='collect':
   import importlib
   retained=collect._RESIDENT
   for name in ['hard_source_scene']:
    if name in sys.modules:importlib.reload(sys.modules[name])
   collect=importlib.reload(collect);collect._RESIDENT=retained
   sys.argv=['icl061_demo.py','--plan',str(B/'inputs/plan.json'),'--case',data['case'],'--gpu',os.environ['ICL061_GPU'],'--out',str(B/'attempts'/data['attempt']),'--active-arm',data.get('arm','right')]
   code=collect.main();result={'returncode':code,'attempt':data['attempt']}
  elif data['op']=='maintenance':
   script=(B/'code'/data['script']).resolve();assert script.is_relative_to(B/'code') and script.suffix=='.py'
   scope={'collect':collect,'B':B,'R':R,'request':data}
   exec(compile(script.read_text(),str(script),'exec'),scope);result=scope.get('result',{})
  elif data['op']=='shutdown':
   for key in ['env','app']:
    resource=collect._RESIDENT.get(key)
    if resource is not None:resource.close()
   status('stopped');break
  else:raise ValueError('Unknown command')
  receipt=dict(status='ok',result=result)
 except BaseException as e:
  traceback.print_exc();receipt=dict(status='error',error=repr(e),traceback=traceback.format_exc())
 receipt.update(token=TOKEN,request_id=data['request_id'],elapsed_s=time.monotonic()-start)
 save('receipt.json',receipt);status('ready',last_request=data['request_id']);print('ICL061_RECEIPT',json.dumps(receipt),flush=True)
