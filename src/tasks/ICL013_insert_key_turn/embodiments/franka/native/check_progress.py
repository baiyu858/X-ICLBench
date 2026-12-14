"""Read-only liveness and actual-delivery audit; snapshots live on data disk."""
import json,os,time,fcntl
from pathlib import Path
from resident_client import identity
from resource_policy import DATA_RUNTIME_FLOOR_BYTES,evidence as resource_policy_evidence
T=Path(__file__).resolve().parents[1]
now=time.time();p=json.load(open(T/'reports/batch_progress.json'));worker=identity();heartbeat=json.load(open(T/'runtime/heartbeat.json'));control=json.load(open(T/'runtime/controller.json'));problems=[]
proc=Path('/proc')/str(control['pid'])
try:
 stat=(proc/'stat').read_text().split()
 if stat[2] in ['Z','X'] or stat[21]!=control['start_ticks']:problems.append('Controller stopped/stale')
except FileNotFoundError:problems.append('Controller missing')
if worker['status']=='poisoned':problems.append('Resident poisoned')
if p['stage']=='paused_on_error':problems.append(p.get('error','Paused on error'))
if p['stage'] in ['collecting','qualifying_motion_without_media','calibrating_lock_grasp'] and now-heartbeat['time']>180:problems.append('Collection heartbeat older than180 seconds')
resources={}
for name,path,floor in [('system','/',4*2**30),('data','/root/autodl-tmp',DATA_RUNTIME_FLOOR_BYTES),('fs','/root/autodl-fs',0)]:
 s=os.statvfs(path);free=s.f_bavail*s.f_frsize;resources[name]=dict(available_bytes=free,free_inodes=s.f_favail)
 if free<floor:problems.append(name+' runtime free floor breached')
 if name=='fs' and s.f_favail<5000:problems.append('FS inode floor breached')
receipts=[]
for path in (T/'reports/nas_uploads').glob('*.json'):
 d=json.load(open(path))
 if d.get('status')=='verified' and d.get('published_reverified') and d.get('local_cleanup',{}).get('completed'):receipts.append(d)
C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
with (C/'maintenance.lock').open('a') as claim_lock:
 fcntl.flock(claim_lock,fcntl.LOCK_EX)
 claim_path=C/'claims/ICL013/owner.json';claim=json.load(open(claim_path))
 if claim.get('claim_id')!='385ec7127164451f808dfc02b7fcdc2d':problems.append('Task claim ownership changed')
 else:
  claim.update(status='batch_monitored_'+p['stage'],controller_pid=control['pid'],controller_start_ticks=control['start_ticks'],worker_pid=worker['pid'],worker_start_ticks=worker['start_ticks'],worker_token=worker['token'],updated_at=now)
  temp=claim_path.with_suffix('.tmp');temp.write_text(json.dumps(claim,indent=2));os.replace(temp,claim_path)
result=dict(time=now,resource_policy=resource_policy_evidence(),stage=p['stage'],source=p.get('source'),verified_and_cleaned=len(receipts),last_delivery_unix=max((d['verified_unix'] for d in receipts),default=0),worker_pid=worker['pid'],controller_pid=control['pid'],heartbeat_age_s=round(now-heartbeat['time'],1),frame=heartbeat.get('frame'),phase=heartbeat.get('phase'),resources=resources,problems=problems)
holds_path=T/'reports/delivery_quality_holds.json';holds=json.load(open(holds_path)) if holds_path.exists() else {}
result.update(qualified_deliveries=sum(d['source_episode'] not in holds for d in receipts),quality_holds=list(holds))
if p['stage']=='collecting' and p.get('attempt'):
 trace_path=T/'attempts'/p['attempt']/'task_trace.jsonl'
 if trace_path.is_file():
  with trace_path.open('rb') as trace_file:
   trace_file.seek(max(0,trace_path.stat().st_size-131072));tail=trace_file.read()
  lines=tail.splitlines()
  for line in reversed(lines[-4:]):
   try:row=json.loads(line)
   except (ValueError,UnicodeDecodeError):continue
   if 'measurement' not in row:continue
   result['live_measurement']=dict(phase=row['phase'],physics_step=row['step'],insertion_depth_mm=round(row['measurement']['depth_m']*1000,2),radial_error_mm=round(row['measurement']['radial_error_m']*1000,2),core_clockwise_deg=round(-row['core_angle_rad']*180/3.141592653589793,2),shackle_open_mm=round(row['shackle_open_m']*1000,2),held={k:dict(drift_mm=round(v['position_drift_m']*1000,3),angle_deg=round(v['angle_drift_deg'],3),closed=v['gripper_closed']) for k,v in row['grasp_observations'].items()})
   break
(T/'reports/monitor_latest.json').write_text(json.dumps(result,indent=2));
with (T/'reports/monitor_history.jsonl').open('a') as out:out.write(json.dumps(result)+'\n')
print(json.dumps(result,ensure_ascii=False))
