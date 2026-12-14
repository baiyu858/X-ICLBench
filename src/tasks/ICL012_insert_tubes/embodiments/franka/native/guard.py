import json,os,time,uuid,fcntl,subprocess,socket
from storage_accounting import materialized
from pathlib import Path
R=Path(__file__).resolve().parent.parent
CO=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
def atomic(p,d):
 p=Path(p);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(d,indent=2,default=str));os.replace(tmp,p)
def resources():
 out={}
 for k,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);out[k]={'path':p,'realpath':os.path.realpath(p),'free_bytes':s.f_bavail*s.f_frsize,'free_inodes':s.f_favail}
 return out

def reserve():
 with (CO/'resources/admission.lock').open('a') as l:
  fcntl.flock(l,fcntl.LOCK_EX)
  owner=json.loads((CO/'claims/ICL012/owner.json').read_text());assert owner['claim_id']=='49fb78ac615247fc8f95a73513ae1774'
  res=resources();other=[]
  for p in (CO/'resources/reservations').glob('*.json'):
   d=json.loads(p.read_text())
   if d.get('status') not in ['released','complete','stopped']:other.append(d)
  mine=[x for x in other if x.get('task_id')=='ICL012']
  if mine:raise RuntimeError('ICL012 already reserved: '+str(mine))
  # Actual GPU free already excludes resident allocations. Credit only verified
  # reservation process identities (and their descendants), with duplicate rows removed.
  gpu_apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
  allocated={}
  for row in gpu_apps.strip().splitlines():
   uid,pid,mib=[v.strip() for v in row.split(',')]
   if mib.isdigit():allocated[(uid,int(pid))]=max(allocated.get((uid,int(pid)),0),int(mib))
  process_tree={}
  for proc in Path('/proc').iterdir():
   if not proc.name.isdigit():continue
   try:
    stat=(proc/'stat').read_text().split();process_tree[int(proc.name)]=(int(stat[3]),stat[21],stat[2])
   except (OSError,ValueError,IndexError):pass
  pending_storage=0;pending_gpu={};gpu_accounts=[];credited_processes=set()
  for x in other:
   if x.get('host',x.get('hostname'))!=socket.gethostname():continue
   if not (x.get('storage') or x.get('gpu_memory_mib') or x.get('data_peak_budget_bytes')):raise RuntimeError('Reservation has no accountable resource fields: '+str(x))
   for storage in x.get('storage',[]):
    budget=int(storage.get('remaining_bytes',storage.get('reserved_bytes',0)))
    stamp=x.get('created_unix',x.get('created_at',0))
    if isinstance(stamp,(float,int)) and stamp:
     credited=materialized(storage['path'],stamp)['allocated_bytes'];budget=max(0,budget-credited)
    pending_storage+=budget
   if 'data_peak_budget_bytes' in x and not x.get('storage'):pending_storage+=int(x['data_peak_budget_bytes'])
   live=set()
   for item in x.get('processes',[]):
    pid=int(item['pid']);seen=process_tree.get(pid)
    if seen and str(item.get('start_ticks'))==seen[1] and seen[2] not in ('Z','X'):live.add(pid)
   while True:
    children={pid for pid,(parent,_,state) in process_tree.items() if parent in live and state not in ('Z','X')}
    if children<=live:break
    live|=children
   budgets=x.get('gpu_memory_mib',{}) or ({x['gpu_uuid']:int(x.get('gpu_peak_budget_MiB',x.get('peak_budget_MiB',0)))} if x.get('gpu_uuid') else {})
   for uid,mib in budgets.items():
    keys={key for key in allocated if key[0]==uid and key[1] in live}-credited_processes
    actual=sum(allocated[key] for key in keys);credited_processes|=keys
    pending=max(0,int(mib)-actual);pending_gpu[uid]=pending_gpu.get(uid,0)+pending
    gpu_accounts.append(dict(task=x.get('task_id'),gpu=uid,reserved_mib=mib,verified_allocated_mib=actual,pending_mib=pending,verified_pids=sorted(live)))
  assert res['system']['free_bytes']>=4*2**30,res
  if res['data']['free_bytes']-pending_storage<6*2**30:raise RuntimeError(f"Data disk admission: free={res['data']['free_bytes']/2**30:.3f} GiB, other unmaterialized reservations={pending_storage/2**30:.3f} GiB; require 5 GiB floor + 1 GiB pilot/cache budget")
  assert res['fs']['free_inodes']>=5000,res
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
  choices=[]
  for row in gpu.strip().splitlines():
   index,uid,free=[x.strip() for x in row.split(',')]
   if int(free)-pending_gpu.get(uid,0)>=14*1024:choices.append((int(free),int(index),uid))
  if not choices:raise RuntimeError('No safe GPU capacity: '+str(dict(snapshot=gpu,accounts=gpu_accounts)))
  free,index,uid=max(choices)
  d={'reservation_id':'icl012_pilot','task_id':'ICL012','claim_id':owner['claim_id'],'host':socket.gethostname(),'status':'reserved','created_at':time.time(),'gpu_index':index,'gpu_uuid':uid,'gpu_peak_budget_MiB':14*1024,'data_peak_budget_bytes':int(1*2**30),'resources_before':res,'other_reservations':other,'measured_gpu_snapshot':gpu,'gpu_reservation_accounting':gpu_accounts,'pid':None,'active_scene_limit':1,'control_entry_limit':1}
  d.update(storage=[{'path':str(R),'device':R.stat().st_dev,'reserved_bytes':2**30,'remaining_bytes':2**30}],physical_gpu_uuids=[uid],gpu_memory_mib={uid:14*1024},processes=[],startup_granted=True,storage_granted=True)
  atomic(CO/'resources/reservations/icl012_pilot.json',d);atomic(R/'reports/admission.json',d)
 return d
if __name__=='__main__':print(json.dumps(reserve(),indent=2))
