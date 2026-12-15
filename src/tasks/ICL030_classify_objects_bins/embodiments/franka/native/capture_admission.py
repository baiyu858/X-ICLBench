from pathlib import Path
import json,os,time,fcntl
B=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination');own=json.loads((B/'reports/resource_reservation.json').read_text());data_dev=B.stat().st_dev

def allocation(root,created):
 files={}
 for p in Path(root).rglob('*'):
  if p.is_symlink() or not p.is_file():continue
  st=p.stat()
  if st.st_dev==data_dev and st.st_ctime>=created:files[(st.st_dev,st.st_ino)]=st.st_blocks*512
 return sum(files.values())
def gate(requested_bytes=None):
 with (C/'resources/admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);other=0;accounts=[]
  active=json.loads((C/'resources/reservations'/(own['reservation_id']+'.json')).read_text())
  assert active.get('status')=='active','Capture requires active own reservation'
  proc=Path('/proc')/str(active['worker_pid'])/'stat'
  assert proc.exists() and proc.read_text().split()[21]==active['worker_start_ticks'],'Resident identity mismatch'
  for p in (C/'resources/reservations').glob('*.json'):
   d=json.loads(p.read_text())
   if d.get('status') in ('released','completed') or d.get('reservation_id')==own['reservation_id']:continue
   for entry in d.get('storage',[]):
    n=allocation(entry['path'],d.get('created_at',d.get('created_unix',time.time())));reserved=entry.get('reserved_bytes',entry.get('remaining_bytes',0));remaining=min(entry.get('remaining_bytes',reserved),max(0,reserved-n));other+=remaining;accounts.append({'task':d.get('task_id'),'materialized_bytes':n,'unmaterialized_bytes':remaining})
  st=os.statvfs('/root/autodl-tmp');free=st.f_bavail*st.f_frsize;sys=os.statvfs('/');fs=os.statvfs('/root/autodl-fs');need=int(.40*2**30) if requested_bytes is None else max(int(.08*2**30),int(requested_bytes));passed=free-other-need>=5*2**30 and sys.f_bavail*sys.f_frsize>=4*2**30 and fs.f_favail>=5000
  r={'time':time.time(),'passed':passed,'data_free_bytes':free,'other_unmaterialized_reserved_bytes':other,'requested_additional_capture_bytes':need,'minimum_free_after_reservations_bytes':5*2**30,'accounts':accounts,'free_after_all_reservations_bytes':free-other-need}
  if passed:
   p=C/'resources/reservations'/(own['reservation_id']+'.json');d=json.loads(p.read_text());n=allocation(B,d.get('created_at',d['created_unix']));d['storage']=[{'path':str(B),'device':data_dev,'reserved_bytes':n+need,'remaining_bytes':need}];d['additional_data_disk_budget_bytes']=need;d['capture_admission']=r;d['updated_at']=time.time();p.write_text(json.dumps(d,indent=2));(B/'reports/resource_reservation.json').write_text(json.dumps(d,indent=2))
  (B/'reports/capture_admission.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':print(json.dumps(gate(),indent=2))
