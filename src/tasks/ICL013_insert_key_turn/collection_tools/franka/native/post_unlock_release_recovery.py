"""One bounded release-order repair, followed by exact reset and full preflight."""
import hashlib,json,time
from pathlib import Path

def atomic(path,value):
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def eligible(failed):
 return bool(failed.get('status')=='qualification_failed'
  and 'Refusing post-unlock elbow/palm crossing place_slot_measured_descent:' in str(failed.get('error',''))
  and failed.get('mechanism',{}).get('success')
  and any(row.get('event')=='bimanual_operation_completed' for row in failed.get('bimanual',{}).get('events',[]))
  and not failed.get('bimanual',{}).get('violated',False)
  and not failed.get('post_unlock_hold_losses'))

def recover(task,source,execute):
 task=Path(task);last=json.loads((task/'runtime/last_qualification.json').read_text())
 qualification=Path(last['result']);assert qualification.is_relative_to(task/'reports/qualifications')
 failed=json.loads(qualification.read_text())
 if failed.get('source_episode')!=source or not eligible(failed):return False
 recipe_path=task/'configs/motion_recipe.json';before=recipe_path.read_bytes();recipe=json.loads(before)
 if recipe.get('released_key_home_before_lock_by_source',{}).get(source):return False
 folder=task/'reports/post_unlock_release_recovery'/source.replace('/','_');folder.mkdir(parents=True,exist_ok=True)
 record=folder/'attempted.json'
 if record.exists():return False
 proof=dict(time=time.time(),source=source,qualification=str(qualification),qualification_sha256=hashlib.sha256(qualification.read_bytes()).hexdigest(),recipe_sha256=hashlib.sha256(before).hexdigest(),status='attained_guard_started',maximum_recoveries=1)
 atomic(record,proof);request=dict(proof,report=str((folder/'attained_guard.json').relative_to(task)))
 atomic(task/'runtime/post_unlock_release_recovery_request.json',request)
 script=task/'code/repairs/prepare_post_unlock_release_recovery.py'
 receipt=execute('maintenance',script=script.name,sha256=hashlib.sha256(script.read_bytes()).hexdigest(),timeout=120)
 if receipt['status']!='ok':raise RuntimeError('Post-unlock release recovery guard failed: '+str(receipt))
 guard=json.loads((task/request['report']).read_text());assert guard['passed'] and guard['actual_contact_acceptance']['passed']
 assert recipe_path.read_bytes()==before,'Recipe changed during release recovery guard'
 for name in ['released_key_home_before_lock_by_source','slot_vertical_release_by_source','side_descent_preserve_wrist_rotation_by_source']:recipe.setdefault(name,{})[source]=True
 atomic(recipe_path,recipe)
 proof.update(status='source_only_release_order_applied',attained_guard=request['report'],recipe_before_sha256=hashlib.sha256(before).hexdigest(),recipe_after_sha256=hashlib.sha256(recipe_path.read_bytes()).hexdigest(),initial_scene_unchanged=True,all_collision_thresholds_unchanged=True,full_reset_physical_qualification_required=True)
 atomic(record,proof);return True
