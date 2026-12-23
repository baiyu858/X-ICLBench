"""Qualify new geometry in real physics without allocating full five-view media."""
assert not c.capture
import hotload,traceback
c.__class__=hotload.load('controls',TASK/'code/controls.py').Control
policy_map_path=RUNTIME/'qualification_policy_overrides.json';policy_map=json.loads(policy_map_path.read_text()) if policy_map_path.exists() else {};policy_name=policy_map.get(effective['delivery_relative'],'wrist_range_strategy_v4.py');policy=hotload.load('qualification_policy',TASK/'code'/policy_name)
qualified=TASK/'runtime/qualification'/effective['delivery_relative'];qualified.mkdir(parents=True,exist_ok=True)
assert not (qualified/'trajectory.jsonl').exists() and not (qualified/'trajectory.jsonl.gz').exists(),'Existing qualification evidence requires explicit causal recovery before another attempt'
(qualified/'effective_scene.json').write_text(json.dumps(effective,indent=2))
isolation=json.loads((RUNTIME/'scene_isolation_audit.json').read_text());assert isolation['passed'] and isolation['delivery']==effective['delivery_relative'];(qualified/'scene_isolation_audit.json').write_text(json.dumps(isolation,indent=2))
(qualified/'code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (TASK/'code').glob('*.py')},indent=2))
c.frames=0;c.step=0;c.diagnostic_mode=True;c.out=qualified;c.report={'source_episode':effective['source_episode'],'delivery_relative':effective['delivery_relative'],'source_layout_sha256':effective['original_layout_sha256'],'accepted':False,'qualification_only':True,'scene_isolation_version':2,'qualification_policy':policy_name,'policy_sha256':hashlib.sha256((TASK/'code'/policy_name).read_bytes()).hexdigest()};c.diagnostic_trace=(qualified/'trajectory.jsonl').open('w');start=time.perf_counter();qualification_error=None
try:
 policy.run(c)
 c.report.update(accepted=True,final_pairs=[c.metric(i) for i in range(3)],frames=c.frames,duration_s=c.frames/30,wall_s=time.perf_counter()-start,home_measured={s:np.asarray(rm.get_joint(ro)[0]).tolist() for s,ro in robots.items()},home_targets={s:q.tolist() for s,q in home.items()})
except BaseException as exc:
 c.report.update(error=repr(exc),traceback=traceback.format_exc(),frames=c.frames,wall_s=time.perf_counter()-start);qualification_error=exc
finally:
 c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()

if qualification_error is not None:
 from defer_motion import defer,HINTS
 experimental_policies={'opposite_wrist_strategy_v5.py','preflight_grasp_strategy_v6.py','continuation_transfer_strategy_v7.py','measured_feed_strategy_v8.py','deeper_grip_strategy_v9.py'}
 if policy_name not in experimental_policies or not isinstance(qualification_error,RuntimeError) or not any(hint in str(qualification_error) for hint in HINTS) or (RUNTIME/'POISONED').exists():
  raise qualification_error
 failed_policy_name=policy_name;trial_delivery=effective['delivery_relative'];trial_layout_sha=effective['original_layout_sha256'];trial_error=repr(qualification_error)
 assert not c.capture
 preserved=defer(trial_delivery,str(qualification_error));trial_evidence=preserved['by_layout_sha256'][trial_layout_sha]
 # The archive is preserved and SHA-verified. The same unmodified scene gets
 # one standard-policy attempt; the standard failure path still defers it.
 index_path=TASK/'reports/deferred_motion.json';index=json.loads(index_path.read_text());assert index['by_layout_sha256'][trial_layout_sha]['evidence']==trial_evidence['evidence'];del index['by_layout_sha256'][trial_layout_sha];temporary=index_path.with_suffix('.baseline.tmp');temporary.write_text(json.dumps(index,indent=2));temporary.replace(index_path)
 policy_map=json.loads(policy_map_path.read_text());policy_map[trial_delivery]='wrist_range_strategy_v4.py';temporary=policy_map_path.with_suffix('.baseline.tmp');temporary.write_text(json.dumps(policy_map,indent=2));temporary.replace(policy_map_path)
 fallback_record=TASK/'reports'/(trial_delivery.replace('/','_')+'_policy_trial_fallback.json');fallback_record.write_text(json.dumps({'time':time.time(),'delivery_relative':trial_delivery,'failed_trial_policy':failed_policy_name,'trial_error':trial_error,'preserved_trial_evidence':trial_evidence,'fallback_policy':'wrist_range_strategy_v4.py','same_source_layout_sha256':trial_layout_sha,'success_counted':False,'maximum_baseline_retries':1},indent=2))
 exec(compile((TASK/'code/switch_layout_command.py').read_bytes(),str(TASK/'code/switch_layout_command.py'),'exec'),globals())
 exec(compile((TASK/'code/qualify_layout_command.py').read_bytes(),str(TASK/'code/qualify_layout_command.py'),'exec'),globals())
 c.report['preceding_policy_trial']=str(fallback_record);c.save()
