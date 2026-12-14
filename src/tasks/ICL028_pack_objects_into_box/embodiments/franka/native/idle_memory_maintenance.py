"""Return only this idle resident's unused allocator pages to the OS."""
import ctypes,gc,json,os,time
from pathlib import Path
def trim():
 import run_franka
 assert getattr(run_franka,'LAST_ENV',None) is None
 assert getattr(run_franka,'ACTIVE_CONTEXT',None) is None
 def rss():
  return int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:')))*1024
 before=rss();collected=gc.collect();result=ctypes.CDLL(None).malloc_trim(0)
 proof=dict(time=time.time(),pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],action='glibc malloc_trim on own idle resident only',rss_before_bytes=before,rss_after_bytes=rss(),gc_collected=collected,allocator_result=result,scene_active=False,files_deleted=0)
 p=Path(__file__).resolve().parents[1]/'reports/batch_diagnostics/last_idle_heap_trim.json';p.write_text(json.dumps(proof,indent=2)+'\n')
 return proof
