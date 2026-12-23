"""Compact in-session status; no simulation or controller commands."""
from pathlib import Path
import json,os,sys,time

B=Path(__file__).resolve().parents[1]
def read(relative,default=None):
 try:return json.loads((B/relative).read_text())
 except (OSError,ValueError):return default if default is not None else {}

now=time.time();progress=read('reports/batch_progress.json');heart=read('runtime/heartbeat.json')
index=read('reports/delivered_index.json');policy=read('reports/supervision_policy.json')
worker=read('runtime/worker.json');worker_live=False
try:
 stat=Path('/proc',str(worker['pid']),'stat').read_text().split()
 worker_live=stat[2]!='Z' and stat[21]==str(worker['start_ticks'])
except (OSError,KeyError):pass
case=progress.get('case');proof=read('reports/qualification/'+case+'/passed.json') if case else {}
admission=read('reports/capture_admission.json')
out={'time':now,'delivered':index.get('delivered'),'case':case,'controller_phase':progress.get('phase'),
 'worker_live':worker_live,'worker_pid':worker.get('pid'),'heartbeat':heart,
 'heartbeat_age_s':round(now-heart.get('time',now),1),
 'free_GiB':{name:round(os.statvfs(path).f_bavail*os.statvfs(path).f_frsize/2**30,3) for name,path in [('system','/'),('data','/root/autodl-tmp')]},
 'fs_free_inodes':os.statvfs('/root/autodl-fs').f_favail,
 'admission':{'passed':admission.get('passed'),'age_s':round(now-admission.get('time',now),1),'requested_MiB':round(admission.get('requested_additional_capture_bytes',0)/2**20,1),'deficit_MiB':round(max(0,admission.get('minimum_free_after_reservations_bytes',0)-admission.get('free_after_all_reservations_bytes',0))/2**20,1)},
 'qualified':{k:proof[k] for k in ('frames','duration_s','attempts','wall_s') if k in proof}}
history=read('reports/qualification/'+case+'/history.json',[]) if case else []
if history:
 last=history[-1];out['qualification_history']={'completed_attempts':len(history),'updated_age_s':round(now-(B/'reports/qualification'/case/'history.json').stat().st_mtime,1),'last_failed_object':last.get('active'),'last_error':str(last.get('error',''))[:160]}
# Controller waiting labels can be stale while a retried resident command progresses.
out['effective_phase']=progress.get('phase')
if progress.get('phase') in ('qualifying_and_collecting','awaiting_capture_resource_admission') and admission.get('passed') and now-heart.get('time',0)<60:
 out['effective_phase']='recording' if heart.get('capture') else 'qualifying'
if progress.get('error'):out['last_controller_error']=progress['error'][:500]
elapsed=now-policy.get('last_speed_report_at',now);new=index.get('delivered',0)-policy.get('last_speed_report_delivered',index.get('delivered',0))
out['speed_window']={'elapsed_s':round(elapsed,1),'new_verified':new,'verified_per_hour':round(new*3600/elapsed,3) if elapsed>0 else 0,'due':elapsed>=900}
if '--record-speed' in sys.argv:
 record={'at':now,'nas_verified':index.get('delivered'),'new_verified':new,'window_s':elapsed,'verified_per_hour':new*3600/elapsed if elapsed>0 else 0,'active_case':case,'active_heartbeat':heart,'resources_GiB':out['free_GiB']}
 baseline=read('reports/actual_runtime_baseline.json')
 if baseline and index.get('delivered',0)>baseline['delivered']:
  total=now-baseline['at'];count=index['delivered']-baseline['delivered'];record.update(run_rate_per_hour=count*3600/total,run_s_per_delivery=total/count)
 with (B/'reports/supervision_speed_reports.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
 policy.update(last_speed_report_at=now,last_speed_report_delivered=index.get('delivered'))
 (B/'reports/supervision_policy.json').write_text(json.dumps(policy,indent=2));out['recorded_speed_report']=record
print(json.dumps(out,ensure_ascii=False))
