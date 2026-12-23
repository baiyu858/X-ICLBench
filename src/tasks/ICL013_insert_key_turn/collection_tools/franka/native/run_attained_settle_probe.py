from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
progress=json.load(open(T/'reports/batch_progress.json'));progress.pop('error',None);progress.update(stage='diagnosing_grasp_settling',updated_at=time.time());atomic(T/'reports/batch_progress.json',progress)
p=T/'code/repairs/probe_attained_grasp_settling.py';r=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=300);assert r['status']=='ok',r
