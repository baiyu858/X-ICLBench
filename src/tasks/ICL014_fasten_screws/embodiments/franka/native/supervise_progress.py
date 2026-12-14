"""Read-only 30-second watchdog; serial controller owns all simulation actions."""
from pathlib import Path
import time,json,os,fcntl
B=Path(__file__).resolve().parents[1]
from publish_episode import run_transport
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}
def identity(d):
 try:
  p=Path('/proc')/str(d['pid']);return p.joinpath('stat').read_text().split()[21]==str(d['start_ticks']) and p.joinpath('status').read_text().split('State:')[1].split()[0] not in ('Z','X')
 except (OSError,KeyError):return False
with (B/'runtime/supervision.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 history=[];last_event=None;last_NAS_probe=0;NAS_probe_warning=None;NAS_probe_ms=None
 while True:
  now=time.time();p=read(B/'reports/batch_progress.json');h=read(B/'runtime/heartbeat.json');w=read(B/'runtime/worker.json');controller=read(B/'runtime/batch_controller.json');receipts=[read(x) for x in (B/'reports/nas_uploads').glob('*.json')];done=[x for x in receipts if x.get('status')=='verified' and x.get('post_publish_full_sha256') and x.get('local_cleanup',{}).get('completed')];alerts=[]
  if not identity(w):alerts.append('resident_identity_or_liveness_failure')
  if not identity(controller) and len(done)<150:alerts.append('serial_controller_stopped')
  if p.get('status') in ('needs_recovery','needs_motion_recovery'):alerts.append(p.get('stage'))
  if h.get('pid')==w.get('pid') and h.get('capture') and now-h.get('time',0)>180:alerts.append('capture_heartbeat_stale')
  for name,path,floor in [('system','/',4*2**30),('data','/root/autodl-tmp',5*2**30)]:
   st=os.statvfs(path)
   if st.f_bavail*st.f_frsize<floor:alerts.append(name+'_disk_below_floor')
  st=os.statvfs('/root/autodl-fs')
  if st.f_favail<5000:alerts.append('shared_fs_inode_below_floor')
  if now-last_NAS_probe>=300:
   sockets=[path for path in Path('/root/autodl-tmp/ljx-f/icl014_transport').glob('ssh_*') if path.is_socket()]
   if sockets:
    probe_started=time.monotonic()
    try:
     # Only the established task socket is allowed. ProxyCommand=false prevents
     # the probe from opening a replacement connection when its master is gone.
     result=run_transport(['ssh','-F','/dev/null','-T','-S',str(sockets[0]),'-o','ControlMaster=no','-o','BatchMode=yes','-o','ProxyCommand=false','ouziyi@127.0.0.1','true'],timeout=8)
     NAS_probe_warning=None if result.returncode==0 else 'nas_mux_keepalive_failed'
    except Exception:NAS_probe_warning='nas_mux_keepalive_failed'
    NAS_probe_ms=(time.monotonic()-probe_started)*1000
   last_NAS_probe=now
  if NAS_probe_warning:alerts.append(NAS_probe_warning)
  history=[x for x in history if now-x['time']<180]
  current={'time':now,'frame':h.get('frame',0),'attempt':h.get('attempt')}
  rate=None
  for x in history:
   if x['attempt']==current['attempt'] and current['frame']>x['frame'] and now-x['time']>=20:
    rate=(current['frame']-x['frame'])/(now-x['time']);break
  history.append(current)
  d={'time':now,'interval_s':30,'delivered':len(done),'target':150,'stage':p.get('stage'),'source':p.get('active_source'),'frame':h.get('frame'),'capture':h.get('capture'),'rolling_capture_fps':rate if h.get('capture') else None,'worker_identity_healthy':identity(w),'controller_identity_healthy':identity(controller),'alerts':alerts,'heartbeat_age_s':now-h.get('time',now),'last_NAS_keepalive_unix':last_NAS_probe,'NAS_keepalive_ms':NAS_probe_ms,'last_closed_loop_s':p.get('last_timing_s',{}).get('episode_total_s')}
  tmp=B/'reports/supervision.partial';tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,B/'reports/supervision.json')
  event=(d['delivered'],d['stage'],d['source'],tuple(alerts))
  if event!=last_event:
   with (B/'logs/supervision_events.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
   print(json.dumps(d),flush=True);last_event=event
  if len(done)==150:break
  time.sleep(30)
