"""One finite, evidence-bound key approach repair; never bypass physical proof."""
import hashlib,json,time
from pathlib import Path

def atomic(path,value):
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def eligible(failed):
 return (failed.get('status')=='qualification_failed'
         and 'No feasible grasp approach key:' in str(failed.get('error',''))
         and 'key' not in failed.get('grasp_references',{})
         and not failed.get('bimanual',{}).get('violated',False))

def recover(task,source,execute):
 task=Path(task);last=json.loads((task/'runtime/last_qualification.json').read_text())
 qualification=Path(last['result'])
 assert qualification.is_relative_to(task/'reports/qualifications')
 failed=json.loads(qualification.read_text())
 if failed.get('source_episode')!=source or not eligible(failed):return False
 folder=task/'reports/key_grasp_recovery'/source.replace('/','_');folder.mkdir(parents=True,exist_ok=True)
 record=folder/'attempted.json'
 if record.exists():return False
 recipe_path=task/'configs/motion_recipe.json';before=recipe_path.read_bytes()
 request=dict(source=source,recipe_sha256=hashlib.sha256(before).hexdigest())
 proof=dict(time=time.time(),source=source,qualification=str(qualification),qualification_sha256=hashlib.sha256(qualification.read_bytes()).hexdigest(),status='bounded_scan_started',maximum_recoveries=1)
 atomic(record,proof)
 selected=None
 for mode,script in [('original','scan_current_key_grasp.py'),('forward','scan_current_key_forward_grasp.py')]:
  report=task/'reports/key_grasp_scans'/source.replace('/','_')/(mode+'_automatic_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json')
  request['report']=str(report.relative_to(task));atomic(task/'runtime/key_grasp_scan_request.json',request)
  path=task/'code/repairs'/script
  receipt=execute('maintenance',script=script,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),timeout=240)
  if receipt['status']!='ok':raise RuntimeError('Bounded key scan failed: '+str(receipt))
  scan=json.loads(report.read_text());selected=scan['selected']
  proof.setdefault('scans',[]).append(dict(mode=mode,report=str(report),candidates=len(scan['rows']),wall_s=scan['wall_s']))
  if selected:break
 if selected is None:
  proof.update(status='no_bounded_candidate',full_retry_performed=False);atomic(record,proof);return False
 assert recipe_path.read_bytes()==before,'Recipe changed during key scan'
 assert selected['passed'] and len(selected['steps'])==8 and all(x.get('passed') and x['full_clearance']['passed'] for x in selected['steps'])
 assert selected['minimum_margin_rad']>=.02 and abs(selected['yaw_deg'])<=15 and selected['branch'] in [-1.,1.]
 recipe=json.loads(before);branch=str(float(selected['branch']))
 recipe.setdefault('key_jaw_yaw_by_source_deg',{})[source]=selected['yaw_deg']
 recipe.setdefault('grasp_branch_by_source',{}).setdefault(source,{})['key']=selected['branch']
 recipe.setdefault('grasp_joint_seed_by_source',{}).setdefault(source,{}).setdefault('key',{})[branch]=selected['approach_joint_hint']
 recipe.setdefault('pickup_lift_joint_seed_by_source',{}).setdefault(source,{})['key']=selected['steps'][-1]['joint_value']
 if 'translation_m' in selected:
  delta=selected['translation_m'];assert len(delta)==3 and delta[2]==0 and abs(delta[0])<=.04 and 0<=delta[1]<=.10
  path=task/'configs/layout_adjustments.json';adjustments=json.loads(path.read_text());entry=adjustments.setdefault(source,{})
  entry.update(key_and_stand_translation_m=delta,reason='Original finite grasp scan failed; first bounded complete native8stage/paired/self/carried-key chain selected',evidence=str(report.relative_to(task)),original_source_input_preserved=True,source_table_and_orientations_unchanged=True,semantic_authority='User permits bounded semantic-preserving item position adjustments after repeated failure')
  atomic(path,adjustments)
 atomic(recipe_path,recipe)
 proof.update(status='source_only_adjustment_applied',selected={k:v for k,v in selected.items() if k!='steps'},recipe_before_sha256=hashlib.sha256(before).hexdigest(),recipe_after_sha256=hashlib.sha256(recipe_path.read_bytes()).hexdigest(),full_reset_physical_qualification_required=True)
 atomic(record,proof);return True
