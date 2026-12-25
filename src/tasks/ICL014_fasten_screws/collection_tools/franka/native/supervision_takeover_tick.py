"""On-demand supervision tick; resume only an explicitly requested safe checkpoint."""
from pathlib import Path
import fcntl,json,os,statistics,subprocess,sys,time

B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
def read(path):return json.loads(path.read_text())
def alive(identity):
 try:
  stat=(Path('/proc')/str(identity['pid'])/'stat').read_text().split()
  return stat[21]==identity['start_ticks'] and stat[2] not in ('Z','X')
 except (OSError,KeyError,IndexError):return False

def tick():
 now=time.time();progress=read(B/'reports/batch_progress.json');controller=read(B/'runtime/batch_controller.json');restarted=None
 with (B/'runtime/supervision_takeover.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not alive(controller) and progress['stage']=='recoverable_error' and 'Controller upgrade checkpoint before opening media' in progress.get('error',''):
   assert not (B/'runtime/command.py').exists() and not (B/'runtime/POISONED').exists()
   for name in ('batch_controller.lock','client.lock'):
    with (B/'runtime'/name).open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   from client import live
   worker=live();assert read(B/'runtime/initialized.json')['pid']==worker
   with (B/'logs/batch_runner_qualified_first.log').open('ab') as log:
    new=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(B/'code/batch_runner.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   restarted={'time':now,'previous_controller':controller,'new_controller_pid':new.pid,'worker_reused':worker}
   with (B/'reports/controller_safe_checkpoint_activations.jsonl').open('a') as stream:stream.write(json.dumps(restarted)+'\n')
 heartbeat=read(B/'runtime/heartbeat.json');receipts=[]
 worker_path=B/'runtime/worker.json'
 worker_identity=read(worker_path) if worker_path.exists() else {}
 if not worker_identity:
  reservation=read(B/'reports/resource_reservation.json')
  worker_identity={'pid':reservation.get('worker_pid'),'start_ticks':reservation.get('worker_start_ticks')}
 worker_alive=alive(worker_identity)
 for path in (B/'reports/nas_uploads').glob('*.json'):
  r=read(path)
  if r.get('status')=='verified' and r.get('post_publish_full_sha256') and r.get('local_cleanup',{}).get('completed'):receipts.append({'delivery':r['split']+'/'+r['episode'],'verified_unix':r['verified_unix']})
 receipts.sort(key=lambda r:r['verified_unix']);recent=receipts[-5:]
 timings={r['delivery_relative']:r for line in (B/'reports/batch_timings.jsonl').read_text().splitlines() if (r:=json.loads(line))}
 durations=[timings[r['delivery']]['phases']['episode_total_s'] for r in recent if r['delivery'] in timings]
 resources={}
 for name,path in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  stat=os.statvfs(path);resources[name]={'free_GiB':round(stat.f_bavail*stat.f_frsize/2**30,3),'free_inodes':stat.f_favail}
 summary={'time':now,'verified':len(receipts),'latest_verified':receipts[-1] if receipts else None,'stage':progress['stage'],'source':progress.get('active_source'),'heartbeat':heartbeat,'heartbeat_age_s':round(now-heartbeat['time'],2),'worker_identity':worker_identity,'worker_alive':worker_alive,'heartbeat_matches_live_worker':worker_alive and heartbeat.get('pid')==worker_identity.get('pid'),'controller_alive':alive(controller),'checkpoint_exists':(B/'runtime/CONTROLLER_UPGRADE_CHECKPOINT').exists(),'restarted':restarted,'resources':resources,'last5_closed_loop_mean_min':round(statistics.mean(durations)/60,2) if durations else None,'last5_delivery_interval_mean_min':round((recent[-1]['verified_unix']-recent[0]['verified_unix'])/(len(recent)-1)/60,2) if len(recent)>1 else None}
 throughput_path=B/'reports/supervision_throughput_takeover_20261120.json'
 throughput=read(throughput_path) if throughput_path.exists() else {}
 started=throughput.get('takeover_unix',now)
 baseline=throughput.get('takeover_start_verified',throughput.get('verified_deliveries',len(receipts))-throughput.get('new_verified_since_takeover',0))
 added=len(receipts)-baseline
 throughput.update(time=now,verified_deliveries=len(receipts),target=150,takeover_start_verified=baseline,new_verified_since_takeover=added,takeover_unix=started,takeover_average_elapsed_per_new_delivery_s=(now-started)/added if added>0 else None,last_five_deliveries=recent,last_five_mean_delivery_interval_s=(recent[-1]['verified_unix']-recent[0]['verified_unix'])/(len(recent)-1) if len(recent)>1 else None,last_five_successful_closed_loop_average_s=statistics.mean(durations) if durations else None,current_last_delivery_age_s=now-receipts[-1]['verified_unix'] if receipts else None,verified_in_last_hour=sum(r['verified_unix']>=now-3600 for r in receipts),active_source=progress.get('active_source'),active_stage=progress['stage'],notes='Successful closed loops exclude failed layouts and pre-admission waits; actual delivery intervals and takeover elapsed average include them. Only full NAS SHA256 verification plus local cleanup counts.')
 for count,label in ((2,'two'),(3,'three')):
  totals=[timings[r['delivery']]['phases']['episode_total_s'] for r in receipts[-count:] if r['delivery'] in timings]
  throughput['last_'+label+'_successful_closed_loop_average_s']=statistics.mean(totals) if totals else None
 throughput['latest_verified_interval_s']=receipts[-1]['verified_unix']-receipts[-2]['verified_unix'] if len(receipts)>1 else None
 temporary=throughput_path.with_suffix('.tmp');temporary.write_text(json.dumps(throughput,indent=2));os.replace(temporary,throughput_path)
 attempt=Path(heartbeat.get('attempt',''))
 if (attempt/'result.json').is_file():
  result=read(attempt/'result.json');summary['motion']={'released_depths_mm':[(p['nut'],round(p['depth_m']*1000,2)) for p in result.get('released_pairs',[])],'last_depth_mm':[(p['nut'],round(p['depth_m']*1000,2)) for p in result.get('tightening_metrics',[])[-1:]],'error':result.get('error')}
  trace=attempt/('task_trace.jsonl' if heartbeat.get('capture') else 'trajectory.jsonl')
  if result.get('delivery_relative')==progress.get('active_source') and trace.is_file():
   with trace.open('rb') as stream:
    stream.seek(max(0,trace.stat().st_size-32768));tail=stream.read().splitlines()
   for line in reversed(tail):
    try:frame=json.loads(line)
    except json.JSONDecodeError:continue
    summary['motion']['live_trace_frame']=frame['frame_idx'];summary['motion']['live_pairs']=[{'nut':p['nut'],'depth_mm':round(p['depth_m']*1000,2),'xy_mm':round(p['xy_m']*1000,2),'axis_deg':round(p['axis_deg'],2)} for p in frame['pairs']];break
 if '--compact' in sys.argv:
  current=summary['heartbeat_matches_live_worker']
  print(json.dumps({'time':now,'verified':len(receipts),'stage':summary['stage'],'source':summary['source'],'frame':heartbeat.get('frame') if current else None,'phase':heartbeat.get('phase') if current else 'no_current_worker_heartbeat','capture':bool(current and heartbeat.get('capture')),'heartbeat_age_s':summary['heartbeat_age_s'],'worker_alive':worker_alive,'controller_alive':summary['controller_alive'],'restarted':restarted,'data_free_GiB':resources['data']['free_GiB'],'motion':summary.get('motion') if current else None},ensure_ascii=False))
 else:print(json.dumps(summary,ensure_ascii=False))
 with (B/'reports/active_session_supervision.jsonl').open('a') as stream:stream.write(json.dumps(summary)+'\n')
 return summary

if __name__=='__main__':tick()
