"""One bounded branch repair for an inverted lock not yet grasped."""
import hashlib,json,time
from pathlib import Path

def atomic(path,value):
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def eligible(failed):
 error=str(failed.get('error',''))
 if not(failed.get('status')=='qualification_failed'
        and ('Planning failed descend_slot' in error or 'No feasible grasp approach slot:' in error)
        and 'slot' not in failed.get('grasp_references',{})
        and 'key' in failed.get('grasp_references',{})
        and not failed.get('bimanual',{}).get('violated',False)):return False
 quaternion=failed['effective_scene']['effective_layout']['Geometry']['key_slot'][0]['default_ori']
 return 1-2*(quaternion[1]**2+quaternion[2]**2)<-.95

def recover(task,source,execute):
 task=Path(task);last=json.loads((task/'runtime/last_qualification.json').read_text())
 qualification=Path(last['result']);assert qualification.is_relative_to(task/'reports/qualifications')
 failed=json.loads(qualification.read_text())
 if failed.get('source_episode')!=source or not eligible(failed):return False
 folder=task/'reports/inverted_slot_recovery'/source.replace('/','_');folder.mkdir(parents=True,exist_ok=True)
 record=folder/'attempted.json'
 if record.exists():return False
 recipe_path=task/'configs/motion_recipe.json';before=recipe_path.read_bytes()
 proof=dict(time=time.time(),source=source,qualification=str(qualification),qualification_sha256=hashlib.sha256(qualification.read_bytes()).hexdigest(),status='bounded_scan_started',maximum_recoveries=1)
 atomic(record,proof)
 report=task/'reports/inverted_slot_scans'/(source.replace('/','_')+'_automatic_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json')
 request=dict(source=source,recipe_sha256=hashlib.sha256(before).hexdigest(),report=str(report.relative_to(task)))
 atomic(task/'runtime/inverted_slot_scan_request.json',request)
 script=task/'code/repairs/scan_current_inverted_slot_grasp.py'
 receipt=execute('maintenance',script=script.name,sha256=hashlib.sha256(script.read_bytes()).hexdigest(),timeout=240)
 if receipt['status']!='ok':raise RuntimeError('Bounded inverted-lock scan failed: '+str(receipt))
 scan=json.loads(report.read_text());selected=scan['selected'];proof.update(report=str(report),candidates=len(scan['rows']),wall_s=scan['wall_s'])
 if selected is None:
  proof.update(status='no_bounded_candidate',full_retry_performed=False);atomic(record,proof);return False
 assert recipe_path.read_bytes()==before,'Recipe changed during inverted-lock scan'
 assert selected['passed'] and len(selected['steps'])==8 and all(x.get('passed') and x['paired_and_self_clearance']['passed'] for x in selected['steps'])
 assert selected['minimum_margin_rad']>=.02 and -30<=selected['wrist_deg']<=35 and selected['branch'] in [-1.,1.]
 recipe=json.loads(before);branch=str(float(selected['branch']))
 recipe.setdefault('slot_grasp_by_source',{}).setdefault(source,{})['wrist_back_tilt_deg']=selected['wrist_deg']
 recipe.setdefault('grasp_branch_by_source',{}).setdefault(source,{})['slot']=selected['branch']
 recipe.setdefault('grasp_joint_seed_by_source',{}).setdefault(source,{}).setdefault('slot',{})[branch]=selected['approach_joint_hint']
 atomic(recipe_path,recipe)
 proof.update(status='source_only_branch_applied',selected={k:v for k,v in selected.items() if k!='steps'},recipe_before_sha256=hashlib.sha256(before).hexdigest(),recipe_after_sha256=hashlib.sha256(recipe_path.read_bytes()).hexdigest(),layout_unchanged=True,full_reset_physical_qualification_required=True)
 atomic(record,proof);return True
