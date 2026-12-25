from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
reserve(existing=identity());d=json.load(open(T/'reports/batch_progress.json'));d.pop('error',None);d.update(stage='validating_attained_side_operation_and_release',updated_at=time.time());atomic(T/'reports/batch_progress.json',d)
p=T/'code/repairs/probe_attained_side_complete.py';receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=1800);print(receipt,flush=True)
