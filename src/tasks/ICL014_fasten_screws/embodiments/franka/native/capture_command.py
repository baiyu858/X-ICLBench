import traceback
from pxr import UsdLux
assert not c.capture
if (RUNTIME/'CONTROLLER_UPGRADE_CHECKPOINT').exists():
 (RUNTIME/'CONTROLLER_UPGRADE_CHECKPOINT').unlink();raise RuntimeError('Controller upgrade checkpoint before opening media; scene and resident preserved')
if effective['delivery_relative']=='clean/episode001' and not (RUNTIME/'held_target_probe.json').exists():
 try:exec(compile((TASK/'code/held_target_probe_command.py').read_bytes(),str(TASK/'code/held_target_probe_command.py'),'exec'),globals())
 except Exception as probe_error:
  (RUNTIME/'held_target_probe.json').write_text(json.dumps({'passed':False,'error':repr(probe_error)}));c.fast_substeps=False
  apply_native_home(env,common,['left','right'])
  for obj in rigid.values():obj.apply_saved_pose()
  env.sim.scene.write_data_to_sim();env.sim.scene.update(dt=.004);env.sim.sim.forward()
  targets=copy.deepcopy(home);grips={s:.04 for s in robots};c.targets=targets;c.grips=grips
if not (RUNTIME/'viewport_probe.json').exists():exec(compile((TASK/'code/viewport_probe_command.py').read_bytes(),str(TASK/'code/viewport_probe_command.py'),'exec'),globals())
import hotload
contact=hotload.load('contact_kinematics',TASK/'code/contact_kinematics.py')
c.__class__=hotload.load('controls',TASK/'code/controls.py').Control
if hasattr(c,'fk'):c.fk.__class__=contact.ContactKinematics
# Check source scene and canonical hardware before opening media writers.
actual={'table':layout['Table'],'object_initial':{label:{'position':c.pose(label)[0].tolist(),'rotation':c.pose(label)[1].tolist()} for label in c.bounds},'robot_bases':{s:list(ro.entity_origin_pose) for s,ro in robots.items()},'lights':[]}
for p in stage.Traverse():
 if p.HasAPI(UsdLux.LightAPI):
  light=UsdLux.LightAPI(p);actual['lights'].append({'path':str(p.GetPath()),'type':p.GetTypeName(),'intensity':light.GetIntensityAttr().Get(),'exposure':light.GetExposureAttr().Get(),'color':list(light.GetColorAttr().Get())})
from pxr import UsdGeom,Usd
table=env.scene_manager._tables[0];bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(stage.GetPrimAtPath(table.prim_path)).ComputeAlignedRange();actual['table_world_bounds']=[list(bb.GetMin()),list(bb.GetMax())]
actual['table_material_attributes']=[{'prim':str(p.GetPath()),'attribute':a.GetName(),'value':str(a.Get())} for p in Usd.PrimRange(stage.GetPrimAtPath(table.prim_path)) for a in p.GetAttributes() if a.GetName().startswith(('inputs:','material:binding'))]
actual['material_localization']=json.loads((RUNTIME/'localized_materials.json').read_text())
assert actual['table']==effective['original_scene_layout']['Table']
for kind in ['Rigid','Geometry']:
 for category,instances in layout.get(kind,{}).items():
  for inst in instances:
   if inst['label'] in c.bounds:assert np.linalg.norm(c.pose(inst['label'])[0]-inst['default_pos'])<.03
(RUNTIME/'pre_capture_scene.json').write_text(json.dumps(actual,indent=2))
capture_policy_path=RUNTIME/'capture_policy_overrides.json'
capture_policies=json.loads(capture_policy_path.read_text()) if capture_policy_path.exists() else {}
capture_policy=capture_policies.get(effective['delivery_relative'],request.get('policy','qualified_strategy.py'))
exact_qualified_replay_requested=capture_policy=='exact_qualified_replay'
exact_qualified_replay_report=None
if exact_qualified_replay_requested:
 capture_policy='replay_policy.py'
 exact_plan=json.loads((TASK/'inputs/franka'/effective['delivery_relative']/'replay_plan.json').read_text())
 exact_qualified_replay_report=hotload.load('exact_replay_validation',TASK/'code/exact_replay_validation.py').validate(exact_plan,effective)
if capture_policy=='replay_policy.py' and not exact_qualified_replay_requested:
 replay_plan_path=TASK/'inputs/franka'/effective['delivery_relative']/'replay_plan.json'
 if replay_plan_path.exists():
  replay_plan=json.loads(replay_plan_path.read_text())
  if replay_plan.get('reference_kind')=='diagnostic':
   qualification_result=json.loads((Path(replay_plan['baseline'])/'result.json').read_text())
   if qualification_result.get('accepted') and qualification_result.get('qualification_policy') in ('measured_feed_strategy_v8.py','deeper_grip_strategy_v9.py','source_contract_strategy_v10.py','integrated_helix_strategy_v11.py','integrated_helix_pregrasp_strategy_v14.py','integrated_helix_pregrasp_IK_strategy_v15.py','in_place_hex_helix_strategy_v16.py','adaptive_hex_helix_strategy_v17.py','deeper_seating_adaptive_hex_strategy_v18.py','segment_feedback_hex_strategy_v19.py','adaptive_segment_feedback_strategy_v20.py'):capture_policy=qualification_result['qualification_policy']
assert capture_policy in ('replay_policy.py','qualified_strategy.py','wrist_range_strategy_v4.py','continuation_transfer_strategy_v7.py','measured_feed_strategy_v8.py','deeper_grip_strategy_v9.py','source_contract_strategy_v10.py','integrated_helix_strategy_v11.py','integrated_helix_pregrasp_strategy_v14.py','integrated_helix_pregrasp_IK_strategy_v15.py','in_place_hex_helix_strategy_v16.py','adaptive_hex_helix_strategy_v17.py','deeper_seating_adaptive_hex_strategy_v18.py','segment_feedback_hex_strategy_v19.py','adaptive_segment_feedback_strategy_v20.py')
strategy=hotload.load('icl014_strategy',TASK/'code'/capture_policy)
capture_read=hotload.load('cpu_capture_step',TASK/'code/cpu_capture_step.py')
cpu_read_report=capture_read.configure(c)
runloop_probe=hotload.load('runloop_wait_probe',TASK/'code/runloop_wait_probe.py')
runloop_wait_report=runloop_probe.configure(c)
attempt=TASK/'attempts'/(effective['delivery_relative'].replace('/','_')+'_'+time.strftime('%Y%m%dT%H%M%S'))
c.begin(attempt)
c.report.update(physical_clock_limit_s=80,duration_limit_s=80,slow_transition_per_source_workflow=False,capture_policy=capture_policy,exact_qualified_replay_requested=exact_qualified_replay_requested)
if capture_policy!='replay_policy.py':c.report.update(motion_policy='Live measured-pose feedback and collision-checked Franka joint/gripper control; source geometry and dynamics preserved',new_motion_planner_calls='live_feedback',posthoc_speedup_used=False)
c.save()
if exact_qualified_replay_report is not None:(attempt/'exact_qualified_replay_validation.json').write_text(json.dumps(exact_qualified_replay_report,indent=2))
(attempt/'capture_cpu_read_probe.json').write_text(json.dumps(cpu_read_report,indent=2))
(attempt/'runloop_wait_probe.json').write_text(json.dumps(runloop_wait_report,indent=2))
actual['hard_audit']=globals().get('hard_audit')
actual['initial_physics_settling']=json.loads((RUNTIME/'initial_physics_settling.json').read_text())
(attempt/'actual_scene.json').write_text(json.dumps(actual,indent=2))
replay_file=TASK/'inputs/franka'/effective['delivery_relative']/'replay_plan.json'
if replay_file.is_file():(attempt/'replay_plan.json').write_bytes(replay_file.read_bytes())
try:
 strategy.run(c);c.finish()
except BaseException as exc:
 traceback.print_exc();c.finish(error={'exception':repr(exc),'traceback':traceback.format_exc()});raise
