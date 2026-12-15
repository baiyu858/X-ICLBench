"""One lock-only physical diagnostic, under the normal controller/resource locks."""
from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
def stage(name,**kw):
 d=json.load(open(T/'reports/batch_progress.json'));d.pop('error',None);d.update(stage=name,updated_at=time.time(),controller_pid=os.getpid(),controller_start_ticks=Path('/proc/self/stat').read_text().split()[21],**kw);atomic(T/'reports/batch_progress.json',d)
reserve(existing=identity());stage('qualifying_lock_grasp')
atomic(R/'next_source.json',dict(source='clean/episode003'))
for name in ['switch_source.py','probe_lock_grasp_only.py']:
 p=T/'code/repairs'/name;r=execute('maintenance',script=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=1200)
 if r['status']!='ok':stage('paused_on_error',error=r['error']);print(r);raise SystemExit(1)
stage('lock_grasp_probe_passed');print((R/'last_lock_probe.json').read_text())
