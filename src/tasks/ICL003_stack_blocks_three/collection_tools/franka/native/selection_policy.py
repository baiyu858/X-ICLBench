"""Current audit permits local repair, checks source freshness, never overwrites NAS."""
import json,os,subprocess,sys,hashlib
from pathlib import Path
T=Path(__file__).resolve().parents[1]
POLICY='audit_current_NAS_repair_failed_only_no_overwrite'
class ExistingOutputReused(RuntimeError):pass
def assert_missing(row,live=True):
 audit=json.loads((T/'reports/current_existing_delivery_audit.json').read_text())
 match=next(x for x in audit['rows'] if x['source_episode']==row['source_episode'])
 assert match['status'] in ['missing','requires_recollection']
 assert row['status']==match['status'] and row['source_name']==match['source_name']
 assert row['duration_limit_s']==match['duration_limit_s']
 if live:
  if '--live-check' not in sys.argv:
   env=os.environ.copy()
   for k in ['LD_LIBRARY_PATH','PYTHONPATH','PYTHONHOME','CONDA_PREFIX']:env.pop(k,None)
   p=subprocess.run(['/root/miniconda3/bin/python',__file__,'--live-check'],input=json.dumps(row),text=True,capture_output=True,env=env,timeout=90)
   if p.returncode:raise RuntimeError('Source freshness check failed: '+p.stderr[-1800:])
  else:
   from nas_sim_readonly import ReadOnlySFTP
   with ReadOnlySFTP(root='/') as c:
    for name,expected in row['source_files_sha256'].items():
     data=c.read_bytes(row['source_episode']+'/'+name,4*2**20);assert hashlib.sha256(data).hexdigest()==expected,(name,'NAS source changed')
 return True
if __name__=='__main__':assert_missing(json.load(sys.stdin),live=True)
