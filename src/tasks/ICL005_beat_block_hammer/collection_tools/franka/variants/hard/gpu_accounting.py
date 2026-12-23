"""Attribute observed allocations to validated reservation process identities."""
import json,os
from pathlib import Path
C=Path('/root/autodl-tmp/ljx-f/tasks/ICL057_play_Xylophone_38084/coordination_38084')

def valid_pid(record,project=None):
 try:
  pid=int(record['pid']);proc=Path('/proc')/str(pid);fields=(proc/'stat').read_text().split()
  ticks=record.get('start_ticks',record.get('starttime_ticks'))
  if ticks is None or fields[2]=='Z' or fields[21]!=str(ticks):return None
  if project is not None:
   args=(proc/'cmdline').read_text().replace('\0',' ')
   if str(project)+'/' not in args and Path(os.readlink(proc/'cwd')).resolve()!=project:return None
  return pid
 except (OSError,ValueError,KeyError):return None

def materialized_mib(reservation,uid,observed):
 pids={pid for record in reservation.get('processes',[]) if (pid:=valid_pid(record)) is not None}
 # Some owners register only their controller, then adopt a healthy resident
 # launched earlier. Read its own project record after matching the claim;
 # never alter a peer's reservation or infer ownership from PID alone.
 try:
  owner=json.loads((C/'claims'/reservation['task_id']/'owner.json').read_text())
  if owner['claim_id']==reservation['claim_id']:
   roots=[owner.get(k) for k in ('project_root','task_root','project','root','cwd') if owner.get(k)]
   if roots:
    project=Path(roots[0]).resolve()
    for name in ('worker.json','batch_worker.json'):
     path=project/'runtime'/name
     if not path.is_file():continue
     record=json.loads(path.read_text())
     if record.get('claim_id',owner['claim_id'])!=owner['claim_id']:continue
     pid=valid_pid(record,project)
     if pid is not None:pids.add(pid)
 except (OSError,ValueError,KeyError,TypeError):pass
 return sum(observed.get((pid,uid),0) for pid in pids)
