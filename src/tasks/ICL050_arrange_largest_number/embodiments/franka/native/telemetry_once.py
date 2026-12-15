import json,time,os,subprocess
from pathlib import Path
T=Path(__file__).resolve().parents[1]
for _ in range(6):
 state=json.loads((T/'runtime/worker.json').read_text());pid=state['pid'];rss=0
 try:rss=int(next(l.split()[1] for l in Path('/proc',str(pid),'status').read_text().splitlines() if l.startswith('VmRSS:')))*1024
 except (FileNotFoundError,StopIteration):pass
 d=dict(time=time.time(),pid=pid,status=state['status'],worker_rss_bytes=rss,cgroup_current_bytes=int(Path('/sys/fs/cgroup/memory.current').read_text()),mounts={})
 for k,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);d['mounts'][k]=dict(free_bytes=s.f_bavail*s.f_frsize,free_inodes=s.f_favail,device=os.stat(p).st_dev)
 d['gpu_memory']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip()
 with (T/'logs/pilot_resources.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
 time.sleep(5)
print(json.dumps(d),flush=True)
