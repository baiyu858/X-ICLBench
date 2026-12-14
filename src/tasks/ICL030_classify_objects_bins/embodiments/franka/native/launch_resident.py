import fcntl,json,os,pathlib,subprocess,time,socket,uuid,sys
B=pathlib.Path(__file__).resolve().parents[1];R=B/'runtime';C=pathlib.Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination');token=json.loads((B/'reports/owner.json').read_text())['claim_id'];lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def save(p,d):tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
# Bootstrap budget covers initialization/cache only; recording separately reserves0.55GiB.
assert not (R/'STORAGE_RELAYOUT').exists(),'Storage relocation still in progress'
bootstrap_budget_GiB=.25 if '--cached-initialization' in sys.argv else .65
if '--cached-initialization' in sys.argv:assert (R/'cache/kit/cache/DerivedDataCache').is_dir(),'No measured warm cache'
def space():
 return {n:{'available_bytes':(v:=os.statvfs(p)).f_bavail*v.f_frsize,'free_inodes':v.f_favail,'path':p} for n,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
with (C/'resources/admission.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 assert json.loads((C/'claims/ICL030/owner.json').read_text())['claim_id']==token
 assert json.loads((B/'assets/shared/manifest.json').read_text())['status']=='verified_complete'
 rs=space();assert rs['system']['available_bytes']>=4*2**30 and rs['data']['available_bytes']>(5+bootstrap_budget_GiB)*2**30 and rs['fs']['free_inodes']>=5000,rs
 gpus=[line.strip().split(', ') for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()]
 current=[]
 for p in (C/'resources/reservations').glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status') not in ['released','completed']:current.append(d)
 assert not any(d.get('task_id')=='ICL030' for d in current),'Existing ICL030 reservation'
 outstanding=0;storage_accounting=[]
 for d in current:
  for entry in d.get('storage',[]):
   root=pathlib.Path(entry['path']);allocated={};created=d.get('created_at',d.get('created_unix',time.time()))
   for p in root.rglob('*'):
    if p.is_symlink() or not p.is_file():continue
    st=p.stat()
    if st.st_ctime>=created and st.st_dev==B.stat().st_dev:allocated[(st.st_dev,st.st_ino)]=st.st_blocks*512
   reserved=entry.get('reserved_bytes',entry.get('remaining_bytes',0));remaining=min(entry.get('remaining_bytes',reserved),max(0,reserved-sum(allocated.values())))
   outstanding+=remaining;storage_accounting.append({'task_id':d.get('task_id'),'reservation':d.get('reservation_id'),'root':str(root),'reserved_bytes':reserved,'created_after_reservation_unique_allocated_bytes':sum(allocated.values()),'unmaterialized_bytes_counted':remaining})
 assert rs['data']['available_bytes']-outstanding>=(5+bootstrap_budget_GiB)*2**30,{'reason':'other unmaterialized storage reservations','free':rs['data']['available_bytes'],'outstanding':outstanding,'accounting':storage_accounting}

 observed={}
 for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).strip().splitlines():
  pid,uid,used=[x.strip() for x in line.split(',')]
  if used.isdigit():observed[(int(pid),uid)]=max(observed.get((int(pid),uid),0),int(used))
 gpu_pending={g[1]:0 for g in gpus}
 for d in current:
  for uid,budget in d.get('gpu_memory_mib',{}).items():
   materialized=0
   for proc in d.get('processes',[]):
    path=pathlib.Path('/proc')/str(proc['pid'])/'stat'
    if path.exists() and path.read_text().split()[21]==str(proc.get('start_ticks')):materialized+=observed.get((int(proc['pid']),uid),0)
   gpu_pending[uid]=gpu_pending.get(uid,0)+max(0,budget-materialized)
 gpu=max(gpus,key=lambda x:int(x[2])-gpu_pending[x[1]]);assert int(gpu[2])-gpu_pending[gpu[1]]>20000,{'gpus':gpus,'pending':gpu_pending}
 reservation={'reservation_id':'ICL030_'+uuid.uuid4().hex,'claim_id':token,'task_id':'ICL030','hostname':socket.gethostname(),'status':'reserved','created_unix':time.time(),'gpu_index':int(gpu[0]),'gpu_uuid':gpu[1],'peak_budget_MiB':18000,'additional_data_disk_budget_bytes':int(bootstrap_budget_GiB*2**30),'storage':[{'path':str(B),'device':B.stat().st_dev,'reserved_bytes':int(bootstrap_budget_GiB*2**30),'remaining_bytes':int(bootstrap_budget_GiB*2**30)}],'created_at':time.time(),'physical_gpu_uuids':[gpu[1]],'gpu_memory_mib':{gpu[1]:18000},'processes':[],'startup_granted':True,'storage_granted':True,'storage_accounting':storage_accounting,'observed_gpus':gpus,'resources':rs,'existing_reservations':current,'note':'First-task measured qualification pending; external workloads counted in nvidia-smi observation; no global exclusivity claimed'}
 reservation_path=C/'resources/reservations'/(reservation['reservation_id']+'.json');save(reservation_path,reservation);save(B/'reports/resource_reservation.json',reservation)
stale=R/'worker.json'
if stale.exists():
 previous=json.loads(stale.read_text());proc=pathlib.Path('/proc')/str(previous['pid'])
 assert not proc.exists() or proc.joinpath('stat').read_text().split()[21]!=previous['start_ticks'],'Existing worker identity is still live'
 stale.replace(R/'previous_worker.json')
env=os.environ.copy();repo=pathlib.Path('/autodl-fs/data/ouziyi/workspace/RoboDojo');prefix='/root/autodl-fs/ouziyi/isaac51';cache=R/'cache';cache.mkdir(exist_ok=True)
paths=[str(B/'code'),'/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/code','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code','/autodl-fs/data/kangning/icl059_franka_nas_exact150_20261116/code_v5','/autodl-fs/data/ouziyi/workspace/robodojo',str(repo),str(repo/'third_party/curobo')]+[str(p) for p in (repo/'third_party/IsaacLab/source').iterdir() if p.is_dir()]
env.update(PYTHONPATH=':'.join(paths),ROBODOJO_ROOT=str(repo),ROBODOJO_TASK_ROOT='/autodl-fs/data/ouziyi/workspace/robodojo',ROBODOJO_ASSET_ROOT=str(B/'assets/shared/Assets'),ICL030_GPU=str(gpu[0]),ICL059_KIT_THREADS='4',PYTHONDONTWRITEBYTECODE='1',__GL_SHADER_DISK_CACHE='0',PYTHONNOUSERSITE='1',ISAAC_PATH=prefix+'/lib/python3.11/site-packages/isaacsim',CARB_APP_PATH=prefix+'/lib/python3.11/site-packages/isaacsim/kit',EXP_PATH=prefix+'/lib/python3.11/site-packages/isaacsim/apps',LD_LIBRARY_PATH=prefix+'/lib:/root/autodl-fs/ouziyi/cuda-12.8/lib64',CUDA_HOME='/root/autodl-fs/ouziyi/cuda-12.8',XDG_CACHE_HOME=str(cache),XDG_CONFIG_HOME=str(cache/'config'),XDG_DATA_HOME=str(cache/'data'),ROBODOJO_KIT_PORTABLE_ROOT=str(cache/'kit'),ROBODOJO_KIT_EXTENSIONS=prefix+'/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/exts/3',TORCH_EXTENSIONS_DIR=str(cache/'torch'),CUDA_CACHE_PATH=str(cache/'cuda'),TMPDIR=str(R/'tmp'),ACCEPT_EULA='Y',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',MAX_JOBS='4',CONDA_PREFIX=prefix,PATH=prefix+'/bin:/root/autodl-fs/ouziyi/cuda-12.8/bin:'+env.get('PATH',''))
(R/'tmp').mkdir(exist_ok=True)
with (R/'worker.log').open('a') as log:
 child=subprocess.Popen([prefix+'/bin/python','-u',str(B/'code/resident_worker.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 reservation.update(status='active',controller_pid=os.getpid(),worker_pid=child.pid,processes=[{'pid':child.pid,'start_ticks':pathlib.Path(f'/proc/{child.pid}/stat').read_text().split()[21]}],worker_start_ticks=pathlib.Path(f'/proc/{child.pid}/stat').read_text().split()[21]);save(reservation_path,reservation);save(B/'reports/resource_reservation.json',reservation)
 print(json.dumps(reservation),flush=True)
 while child.poll() is None:
  active_budget=json.loads(reservation_path.read_text())
  allocated={}
  for path in B.rglob('*'):
   if path.is_symlink() or not path.is_file():continue
   st=path.stat()
   if st.st_dev==B.stat().st_dev and st.st_ctime>=reservation['created_at']:allocated[(st.st_dev,st.st_ino)]=st.st_blocks*512
  budget=sum(x.get('reserved_bytes',0) for x in active_budget['storage'])
  if sum(allocated.values())>budget:
   save(B/'reports/resource_stop.json',{'time':time.time(),'worker_pid':child.pid,'reason':'Own phase storage budget exceeded; no unreserved growth','allocated_bytes':sum(allocated.values()),'budget_bytes':budget});child.terminate();break
  rs=space();save(B/'reports/live_resources.json',dict(time=time.time(),resources=rs,pid=child.pid))
  if rs['system']['available_bytes']<4*2**30 or rs['data']['available_bytes']<5*2**30 or rs['fs']['free_inodes']<5000:
   save(B/'reports/resource_stop.json',{'resources':rs,'time':time.time(),'worker_pid':child.pid});child.terminate();break
  time.sleep(5)
 try:child.wait(timeout=30)
 except subprocess.TimeoutExpired:
  save(B/'reports/shutdown_timeout.json',{'time':time.time(),'worker_pid':child.pid,'reason':'Resource stop shutdown did not exit within30s; force termination of this task worker only'})
  child.kill();child.wait()
reservation.update(status='released',exitcode=child.returncode,released_unix=time.time());save(reservation_path,reservation);save(B/'reports/resource_reservation.json',reservation)
