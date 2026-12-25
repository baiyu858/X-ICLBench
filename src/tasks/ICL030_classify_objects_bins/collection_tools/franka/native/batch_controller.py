"""One controller: source -> qualify -> capture -> validate -> NAS verify -> cleanup."""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from client import execute,live
from compact_provenance import compact
B=Path(__file__).resolve().parents[1];R=B/'runtime';P=B/'reports'
def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,path)
def resources():
 return {name:{'free_bytes':(s:=os.statvfs(path)).f_bavail*s.f_frsize,'free_inodes':s.f_favail} for name,path in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
def delivered():
 p=P/'delivered_index.json';return {e['delivery_relative']:e for e in json.loads(p.read_text()).get('episodes',[]) if e['verified']} if p.exists() else {}
def status(case,phase,**extra):
 d={'task':'ICL030_classify_objects_bins','target_total':150,'phase':phase,'case':case,'nas_verified':len(delivered()),'controller_pid':os.getpid(),'controller_start_ticks':Path('/proc/self/stat').read_text().split()[21],'time':time.time(),'resources':resources(),**extra};save(P/'batch_progress.json',d);print(json.dumps({k:d[k] for k in ['case','phase','nas_verified','time']}),flush=True)
def command(path,timeout=2400):
 d=execute(path.read_text(),timeout=timeout)
 if d['status']!='ok':raise RuntimeError(d.get('error','Resident command failure'))
 return d

def ensure_scene():
 while True:
  try:pid=live();break
  except (AssertionError,FileNotFoundError,ProcessLookupError):status(None,'awaiting_resource_admitted_resident');time.sleep(20)
 owner=R/'scene_owner.json';identity=json.loads((R/'worker.json').read_text())
 if not owner.exists() or json.loads(owner.read_text()).get('pid')!=pid:
  status(None,'initializing_single_scene',worker_pid=pid);command(B/'code/init_command.py');save(owner,identity)
 probe=P/'held_target_probe.json'
 if not probe.exists() or json.loads(probe.read_text()).get('worker_pid')!=pid:
  status(None,'qualifying_physics_cache_optimization',worker_pid=pid);command(B/'code/held_target_probe_command.py')
  d=json.loads(probe.read_text());d['worker_pid']=pid;save(probe,d)
 return pid

def validate(attempt,case):
 log=B/'logs'/('validate_'+case.replace('/','_')+'.log')
 with log.open('w') as f:
  p=subprocess.run(['bash',str(B/'code/cpu.sh'),str(B/'code/validate_sample.py'),str(attempt)],stdout=f,stderr=subprocess.STDOUT,timeout=600)
 if p.returncode:raise RuntimeError('Independent validation failed: '+str(log))

def preview(attempt,case):
 if case not in ['clean/episode001','clean/episode002','hard/episode000','hard/episode001']:return
 folder=P/'batch_qualification_previews';folder.mkdir(exist_ok=True)
 for which,args in [('initial',['-ss','0']),('final',['-sseof','-0.04'])]:
  subprocess.run(['ffmpeg','-v','error',*args,'-i',str(attempt/'video.mp4'),'-frames:v','1','-y',str(folder/(case.replace('/','_')+'_'+which+'.png'))],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=60)

def publish(attempt,case):
 log=B/'logs'/('publish_'+case.replace('/','_')+'.log')
 with log.open('w') as f:
  p=subprocess.run(['python3','-u',str(B/'code/publish_episode.py'),str(attempt),'--cleanup-local'],stdout=f,stderr=subprocess.STDOUT,timeout=3600)
 if p.returncode:raise RuntimeError('NAS publication/verification failed, local retained: '+str(log))
 receipt=P/'nas_uploads'/(case.replace('/','_')+'.json');d=json.loads(receipt.read_text());assert d['status']=='verified' and d['post_publish_full_sha256'] and d['local_cleanup']['completed']
 index=B/case;index.mkdir(parents=True,exist_ok=True);save(index/'nas_delivery.json',{'nas_path':d['nas_path'],'receipt':str(receipt),'local_media_cleaned':True})

with (R/'batch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 phases=P/'batch_case_states.json';states=json.loads(phases.read_text()) if phases.exists() else {}
 first=['clean/episode001','hard/episode000','clean/episode002','hard/episode001']
 order=first+[f'{split}/episode{i:03d}' for split in ['clean','hard'] for i in range(75) if f'{split}/episode{i:03d}' not in first]
 limit=4 if '--qualify' in sys.argv else 150;completed=0;current=None
 try:
  pid=ensure_scene()
  for case in order:
   current=case
   if case in delivered():continue
   if completed>=limit:break
   started=time.perf_counter();entry=states.setdefault(case,{});timings=dict(entry.get('timings_s',{}));before=resources()
   entry.setdefault('lifecycle_started_unix',time.time());save(phases,states)
   attempt=Path(entry['attempt']) if entry.get('attempt') else None
   if not attempt or not (attempt/'result.json').exists():
    status(case,'qualifying_and_collecting',worker_pid=pid);save(R/'case_request.json',{'case':case});t=time.perf_counter()
    while True:
     result=execute((B/'code/batch_case_command.py').read_text(),timeout=3000)
     if result['status']=='ok':break
     if 'Shared resource capture admission hold' not in result.get('error',''):raise RuntimeError(result.get('error'))
     status(case,'awaiting_capture_resource_admission',error=result.get('error'));time.sleep(30)
    output=json.loads((R/'case_output.json').read_text());assert output['case']==case;attempt=Path(output['attempt']);entry.update(attempt=str(attempt),phase='candidate');timings['qualification_and_capture_s']=time.perf_counter()-t;entry['timings_s']=dict(timings);save(phases,states)
   v=attempt/'validation.json'
   if not v.exists() or not json.loads(v.read_text()).get('passed'):
    status(case,'validating',attempt=str(attempt));t=time.perf_counter();validate(attempt,case);timings['validation_s']=time.perf_counter()-t
   entry.update(phase='accepted',duration_s=json.loads((attempt/'validation.json').read_text())['duration_s'],timings_s=dict(timings));save(phases,states)
   preview(attempt,case);compact(attempt)
   # Release media growth reserve only after it has materialized; retain80MiB housekeeping.
   from capture_admission import gate
   gate(requested_bytes=0)
   status(case,'uploading_verifying_and_cleaning',attempt=str(attempt));t=time.perf_counter();publish(attempt,case);timings['publish_verify_cleanup_s']=time.perf_counter()-t
   gate(requested_bytes=0)
   entry.update(phase='nas_verified_and_local_cleaned',timings_s=timings,total_wall_s=time.time()-entry['lifecycle_started_unix'],controller_session_wall_s=time.perf_counter()-started,resources_before=before,resources_after=resources(),updated_at=time.time());save(phases,states);completed+=1
   with (P/'batch_timings.jsonl').open('a') as f:f.write(json.dumps({'case':case,**entry})+'\n')
   status(case,'episode_closed_loop_completed',timings_s=timings,worker_pid=pid)
  status(None,'qualification_subset_completed' if '--qualify' in sys.argv else 'all150_completed',completed_this_run=completed,worker_pid=pid)
 except BaseException as exc:
  status(current,'recoverable_error_requires_diagnosis',error=str(exc),traceback=traceback.format_exc());raise
