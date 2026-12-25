from readonly_batch import ReadOnlySFTP,read_many
import json,time
from pathlib import Path
B=Path(__file__).resolve().parents[1];result={}
with ReadOnlySFTP(root='/') as c:
 for p in ['/nas/zyserver_recovery','/nas/ouziyi/datasets/ICL061_solve_equation','/nas/ouziyi/datasets/ICL061_solve_equation/hard','/nas/ouziyi/datasets/sim/ICL061_solve_equation/hard/.incoming','/nas/ouziyi/dataset_hard_inventory/frames','/nas/kangning','/data0/experiments']:
  try:result[p]=c.list(p,3000);print(p,[x['name'] for x in result[p]['entries']],flush=True)
  except Exception as e:result[p]={'error':repr(e)};print(p,repr(e),flush=True)
 paths=['/nas/ouziyi/dataset_hard_inventory/manifest.json','/nas/ouziyi/dataset_hard_inventory/hard_objects_summary.csv']
 d,e=read_many(c,paths)
 for p,raw in d.items():(B/'reports'/Path(p).name).write_bytes(raw)
 result['file_errors']=e
(B/'reports/additional_source_checks.json').write_text(json.dumps(result,indent=2))
