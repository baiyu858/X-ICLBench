assert not c.capture and c.frames==178
qualified=TASK/'runtime/qualification/clean/episode002';assert str(c.out)==str(qualified)
policy=hotload.load('qualification_policy',TASK/'code/qualified_strategy.py');start=time.perf_counter();c.diagnostic_mode=True;c.diagnostic_trace=(qualified/'trajectory.jsonl').open('a');c.report.pop('error',None);c.report.pop('traceback',None)
c.report['causal_recovery']={'frame':178,'method':'15degree wrist yaw selected by complete collision preflight in free air','scene_pose_edits':0,'policy_sha256':hashlib.sha256((TASK/'code/qualified_strategy.py').read_bytes()).hexdigest(),'helper_sha256':hashlib.sha256((TASK/'code/air_entry_recovery.py').read_bytes()).hexdigest()}
try:
 tool=recovery_module.execute(c,0,entry_choice);entry=entry_choice['entry_nut_goal'];side=entry_choice['side'];c.tick('nut0_entry_converge',18)
 for correction in range(8):
  if c.metric(0)['axis_deg']>15:raise RuntimeError('Nut tilted beyond entry bound')
  delta=entry-c.pose('nut0')[0]
  if np.linalg.norm(delta[:2])<.001 and abs(delta[2])<.001:break
  if np.linalg.norm(delta)>.012:delta*=.012/np.linalg.norm(delta)
  hp,hr=c.hand(side);c.local(side,hp+delta,hr,'nut0_entry_correction',duration=.25);c.tick('nut0_entry_correction_settle',12)
 c.report.setdefault('entry_metrics',[]).append(c.metric(0));policy.finish_pair(c,0,tool);policy.run(c,start_index=1)
 c.report.update(accepted=True,final_pairs=[c.metric(i) for i in range(3)],frames=c.frames,duration_s=c.frames/30,recovery_wall_s=time.perf_counter()-start,home_measured={s:np.asarray(rm.get_joint(ro)[0]).tolist() for s,ro in robots.items()},home_targets={s:q.tolist() for s,q in home.items()})
except BaseException as exc:
 c.report.update(error=repr(exc),traceback=traceback.format_exc(),frames=c.frames,recovery_wall_s=time.perf_counter()-start);raise
finally:
 c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
