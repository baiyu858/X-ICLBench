from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
reserve(existing=identity());d=json.load(open(T/'reports/batch_progress.json'));d.update(stage='diagnosing_side_passive_settling',updated_at=time.time());atomic(T/'reports/batch_progress.json',d)
for name in ['load_side_source_for_probe.py','probe_side_passive_settle.py']:
 p=T/'code/repairs'/name;receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=600);assert receipt['status']=='ok',receipt
print('Passive baseline completed; inspect motion before further grasp changes',flush=True)
