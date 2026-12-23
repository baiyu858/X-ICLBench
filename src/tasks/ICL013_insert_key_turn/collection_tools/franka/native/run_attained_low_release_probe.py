from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
progress=json.load(open(T/'reports/batch_progress.json'));progress.pop('error',None);progress.update(stage='diagnosing_attained_table_release',updated_at=time.time());atomic(T/'reports/batch_progress.json',progress)
p=T/'code/repairs/probe_attained_low_table_release.py';r=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=900);assert r['status']=='ok',r
print(json.load(open(T/'reports/source010_attained_low_release_probe.json')),flush=True)
