from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
reserve(existing=identity());d=json.load(open(T/'reports/batch_progress.json'));d.update(stage='diagnosing_side_grasp_geometry',updated_at=time.time());atomic(T/'reports/batch_progress.json',d)
p=T/'code/repairs/inspect_side_grasp_geometry.py';receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=300);print(receipt)
