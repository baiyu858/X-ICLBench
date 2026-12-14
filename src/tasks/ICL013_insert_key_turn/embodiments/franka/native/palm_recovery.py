"""One evidence-bound recovery for identical palm-geometry planning failures."""
import hashlib,json,time
from pathlib import Path

def atomic(path,value):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def only_reachable_palm_failures(rows):
 """Native holder IK failures cannot reach the held-palm geometry check."""
 previews=[row for row in rows if 'key_preview' in row]
 def explained(row):
  if 'key_preview' in row:
   return (row['key_preview'].get('error')=='Held-grasp palm geometry blocks insertion/full turn'
           and row['key_preview'].get('passed') is False)
  return (row.get('holder_status') in ('Fail','Failure')
          or (row.get('holder_status')=='Success'
              and row.get('holder_interarm_clearance',{}).get('passed') is False))
 return bool(previews) and all(explained(row) for row in rows)

def recover(task,source,execute):
 task=Path(task);last=json.loads((task/'runtime/last_qualification.json').read_text())
 path=Path(last['result'])
 if not path.is_relative_to(task/'reports/qualifications'):return False
 failed=json.loads(path.read_text());rows=failed.get('side_presentation_search',{}).get('candidates',[])
 if failed.get('source_episode')!=source or failed.get('status')!='qualification_failed':return False
 if not only_reachable_palm_failures(rows):return False
 folder=task/'reports/palm_recovery'/source.replace('/','_');folder.mkdir(parents=True,exist_ok=True)
 record=folder/'attempted.json'
 if record.exists():return False
 recipe_path=task/'configs/motion_recipe.json';original=recipe_path.read_bytes()
 request=dict(source=source,qualification=str(path),qualification_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),recipe_sha256=hashlib.sha256(original).hexdigest())
 atomic(record,dict(time=time.time(),request=request,status='bounded_diagnosis_started',maximum_recoveries=1))
 atomic(task/'runtime/palm_recovery_request.json',request)
 script=task/'code/repairs/prepare_palm_recovery.py'
 response=execute('maintenance',script=script.name,sha256=hashlib.sha256(script.read_bytes()).hexdigest(),timeout=180)
 if response['status']!='ok':raise RuntimeError('Bounded palm proposal failed: '+str(response))
 proposal=json.loads((folder/'proposal.json').read_text());selected=proposal['selected']
 if not selected:
  atomic(record,dict(time=time.time(),request=request,status='no_bounded_proposal',full_retry_performed=False));return False
 assert recipe_path.read_bytes()==original,'Recipe changed during bounded diagnosis'
 assert 0<=selected['grip_delta_m']<=.006 and selected['geometry']['minimum_palm_box_axis_gap_m']>=.002
 assert selected['key_grip_offset_m'][2]<=.016+1e-9
 if selected.get('expanded_grip_search'):
  assert selected['adverse_depth_geometry']['minimum_palm_box_axis_gap_m']>=.002
 assert selected['insertion_depth_m']>=proposal['source_minimum_insertion_m']+.0025
 recipe=json.loads(original)
 recipe.setdefault('key_grip_offset_by_source',{})[source]=selected['key_grip_offset_m']
 recipe.setdefault('insertion_depth_by_source_m',{})[source]=selected['insertion_depth_m']
 atomic(recipe_path,recipe)
 atomic(record,dict(time=time.time(),request=request,status='source_only_adjustment_applied',selected=selected,layout_unchanged=True,reset_and_full_qualification_required=True))
 return True
