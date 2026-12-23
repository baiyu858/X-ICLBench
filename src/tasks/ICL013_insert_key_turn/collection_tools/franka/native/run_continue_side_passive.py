from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
reserve(existing=identity());p=T/'code/repairs/continue_side_passive_settle.py';receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=600);print(receipt)
