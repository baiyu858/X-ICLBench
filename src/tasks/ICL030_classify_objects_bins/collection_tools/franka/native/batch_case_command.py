import importlib,json,datetime,gzip,hashlib,time,shutil,numpy as np
importlib.invalidate_caches()
import controls,scene_planning,strategy,batch_runtime,qualify_case,planner_clearance,contact_kinematics
for module in (controls,scene_planning,strategy,batch_runtime,qualify_case,planner_clearance,contact_kinematics):importlib.reload(module)
c.__class__=controls.Control
if hasattr(c,'fk'):c.fk.__class__=contact_kinematics.ContactKinematics
clearance_receipt=planner_clearance.install(c)
(TASK/'reports/planner_clearance.json').write_text(json.dumps(clearance_receipt,indent=2))
if not hasattr(c,'body_observer_qualified'):
 from batched_observation import install
 c.body_observer_qualified=install(c)
request=json.loads((RUNTIME/'case_request.json').read_text());case=request['case'];began=time.perf_counter()
import capture_admission
importlib.reload(capture_admission)
gate=capture_admission.gate
# Non-recorded qualification stays within the already admitted boot/housekeeping budget.
# Cache only this source's successful physical qualification under exact action-code hashes.
code_hashes={name:hashlib.sha256((TASK/'code'/name).read_bytes()).hexdigest() for name in ['controls.py','strategy.py','batch_runtime.py','qualify_case.py','semantic_success.py','batched_observation.py','scene_planning.py','planner_clearance.py','contact_kinematics.py']}
motion_settings_path=TASK/'inputs/franka'/case/'motion_settings.json'
code_hashes['case_motion_settings']=hashlib.sha256(motion_settings_path.read_bytes()).hexdigest() if motion_settings_path.exists() else None
proof_file=TASK/'reports/qualification'/case/'passed.json'
proof=json.loads(proof_file.read_text()) if proof_file.exists() else None
# Frozen qualified targets survive planning/default-generator updates. Rehearse again
# only when replay execution, source-motion settings or physics cadence changed.
# Acceptance-only revisions are recorded in proofs but do not change replayed actions.
replay_keys=['controls.py','batch_runtime.py','batched_observation.py','case_motion_settings']
replay_compatible=bool(proof) and all(proof.get('action_code_sha256',{}).get(name)==code_hashes[name] for name in replay_keys)
if not replay_compatible or proof.get('fast_substeps')!=getattr(c,'fast_substeps',False):
 preparation_gib=.08 if case.startswith('clean/') and getattr(c,'hard_layer_path',None) is None else .25
 assert gate(requested_bytes=int(preparation_gib*2**30))['passed'],'Shared resource capture admission hold (scene preparation)'
 proof=qualify_case.qualify(c,case);code_hashes['case_motion_settings']=hashlib.sha256(motion_settings_path.read_bytes()).hexdigest() if motion_settings_path.exists() else None;proof['action_code_sha256']=code_hashes;proof['fast_substeps']=getattr(c,'fast_substeps',False);proof['motion_settings']=json.loads(motion_settings_path.read_text()) if motion_settings_path.exists() else {};proof_file.write_text(json.dumps(proof,indent=2))
capture_gib=((.26 if case.startswith('clean/') else .27) if proof['duration_s']<=45 else .29) if proof['duration_s']<=55 else .40
assert gate(requested_bytes=int(capture_gib*2**30))['passed'],'Shared resource capture admission hold'
# Restore identical source-specific input; replay only this case's qualified action targets.
adjustments=proof['adjustments'];batch_runtime.select_case(c,case,adjustments)
plan_path=TASK/'inputs/franka'/case/'qualified_actions.json.gz';raw=gzip.decompress(plan_path.read_bytes());assert hashlib.sha256(raw).hexdigest()==proof['action_sha256'];plan=json.loads(raw);assert plan['source_layout_sha256']==c.effective['original_layout_sha256']
out=TASK/'attempts'/(case.replace('/','_')+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S'))
c.begin(out);shutil.copy2(RUNTIME/'actual_scene.json',out/'actual_scene.json');(out/'qualification.json').write_text(json.dumps(proof,indent=2));c.report['scene_switch']=c.switch_receipt;c.report['qualified_action_sha256']=proof['action_sha256'];c.report['qualification_wall_s']=proof['wall_s'];c.report['compact_motion']=bool(proof.get('motion_settings',{}).get('compact_motion',False));c.report['motion_settings']=proof.get('motion_settings',{});c.report['planning_clearance_policy']=clearance_receipt
try:
 for row in plan['rows']:
  for side in c.robots:c.targets[side]=np.asarray(row['targets'][side]);c.grips[side]=row['grips'][side]
  held=row['held'];c.held=None if held is None else (held[0],held[1],np.asarray(held[2]))
  c.tick(row['phase'])
 c.held=None;c.report['case_total_wall_s']=time.perf_counter()-began;c.finish()
except BaseException as exc:
 import traceback
 c.finish({'message':str(exc),'traceback':traceback.format_exc()});raise
(RUNTIME/'case_output.json').write_text(json.dumps({'case':case,'attempt':str(out),'pid':__import__('os').getpid(),'time':time.time()}));print('BATCH_CANDIDATE',case,out,flush=True)
