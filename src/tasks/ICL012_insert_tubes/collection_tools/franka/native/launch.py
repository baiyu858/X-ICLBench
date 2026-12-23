import json,os,fcntl,subprocess,time
from pathlib import Path
from guard import reserve,atomic,CO,R,resources
assert json.loads((R/'reports/assets_ready.json').read_text())['all_task_assets_ready']
assert json.loads((R/'inputs/franka/manifest.json').read_text())['complete']
try:d=reserve()
except BaseException as e:
 atomic(R/'reports/admission_wait.json',{'status':'waiting_resources','reason':repr(e),'time':time.time(),'resources':resources(),'simulation_started':False});raise
log=(R/'runtime/worker.log').open('ab');env=os.environ.copy();env['ICL012_GPU']=str(d['gpu_index'])
p=subprocess.Popen(['bash',str(R/'code/start.sh')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
with (CO/'resources/admission.lock').open('a') as l:
 fcntl.flock(l,fcntl.LOCK_EX)
 current=json.loads((CO/'resources/reservations/icl012_pilot.json').read_text());assert current['claim_id']==d['claim_id'];current.update(pid=p.pid,status='running',processes=[{'pid':p.pid,'start_ticks':Path(f'/proc/{p.pid}/stat').read_text().split()[21]}]);atomic(CO/'resources/reservations/icl012_pilot.json',current)
atomic(R/'reports/batch_progress.json',{'phase':'resident_starting','pid':p.pid,'gpu':d['gpu_index'],'time':time.time(),'source':'clean/episode_000','resources':resources()})
print(json.dumps({'pid':p.pid,'gpu':d['gpu_index'],'log':str(R/'runtime/worker.log')},indent=2))
