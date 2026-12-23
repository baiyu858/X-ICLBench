"""User override: any existing NAS episode is reused without revalidation/recollection."""
import json,time,sys,os,subprocess
from pathlib import Path
T=Path(__file__).resolve().parents[1]
POLICY='reuse_all_existing_nas_outputs_missing_only_v2'
class ExistingOutputReused(RuntimeError):pass
def assert_missing(row,live=True):
 policy=json.loads((T/'reports/execution_policy.json').read_text())
 assert policy['policy']==POLICY and not policy['allow_recollection'] and not policy['allow_replacement']
 key=row['split']+'/'+row['delivery_episode']
 assert key not in policy['reused_existing'], 'Existing NAS output excluded: '+key
 assert row.get('status')=='missing' and not row.get('existing_path'), 'Only missing rows may run'
 if live and os.environ.get('ISAAC_PATH') and '--live-check' not in sys.argv:
  env=os.environ.copy()
  for k in ['LD_LIBRARY_PATH','PYTHONPATH','PYTHONHOME','CONDA_PREFIX']:env.pop(k,None)
  p=subprocess.run(['/root/miniconda3/bin/python',__file__,'--live-check'],input=json.dumps(row),text=True,capture_output=True,env=env,timeout=90)
  if p.returncode:raise RuntimeError('Clean-environment missing check failed: '+p.stderr[-1800:])
  return True
 if live:
  sys.path.insert(0,'/root/autodl-tmp/ljx-f')
  from nas_sim_readonly import ReadOnlySFTP
  root='/nas/ouziyi/datasets/sim_franka/ICL003_stack_blocks_three'
  with ReadOnlySFTP(root='/') as c:
   top=c.list(root,1000)
   if any(e['name']==row['split'] and e.get('directory') for e in top['entries']):
    listing=c.list(root+'/'+row['split'],1000)
    if any(e['name']==row['delivery_episode'] for e in listing['entries']):
     raise ExistingOutputReused('NAS output now exists; reuse without audit/recollection: '+key)
 return True

if __name__=='__main__':assert_missing(json.load(sys.stdin),live=True)
