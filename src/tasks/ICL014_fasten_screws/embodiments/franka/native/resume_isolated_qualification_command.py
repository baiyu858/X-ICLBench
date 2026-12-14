assert not c.capture
qualified=TASK/'runtime/qualification/clean/episode003'
prior=json.loads((qualified/'result.json').read_text());assert not prior['accepted'];assert str(c.out)==str(TASK/'runtime/diagnosis_reverse_home')
before=(qualified/'trajectory.jsonl').read_bytes();(qualified/'failed_before_home_recovery.json').write_text(json.dumps(prior,indent=2))
chunks=[(TASK/'runtime'/name/'trajectory.jsonl').read_bytes() for name in ['diagnosis_home_recovery','diagnosis_reverse_home']]
combined=before+b''.join(chunks);records=[json.loads(s) for s in combined.splitlines()];assert [r['frame_idx'] for r in records]==list(range(c.frames))
(qualified/'trajectory.jsonl').write_bytes(combined)
c.out=qualified;c.report=prior;c.report.pop('error',None);c.report.pop('traceback',None)
c.report['causal_recovery']={'scene_isolation_version':2,'source_poses_modified':False,'before_trace_sha256':hashlib.sha256(before).hexdigest(),'appended_home_recovery_sha256':[hashlib.sha256(x).hexdigest() for x in chunks],'prior_policy_sha256':prior['policy_sha256'],'policy_sha256':hashlib.sha256((TASK/'code/robust_strategy.py').read_bytes()).hexdigest(),'routing_sha256':hashlib.sha256((TASK/'code/routing.py').read_bytes()).hexdigest(),'method':'Actual collision-checked reverse sections followed by direct home; full physical chronology retained'}
c.report['released_pairs']=[c.metric(0)];assert all(c.metric(0)[k]<v for k,v in [('xy_m',.003),('axis_deg',15)]) and c.metric(0)['depth_m']>=.008
c.diagnostic_mode=True;c.diagnostic_trace=(qualified/'trajectory.jsonl').open('a');start=time.perf_counter()
try:
 policy=hotload.load('qualification_policy',TASK/'code/robust_strategy.py');policy.run(c,start_index=1)
 c.report.update(accepted=True,final_pairs=[c.metric(i) for i in range(3)],frames=c.frames,duration_s=c.frames/30,recovery_wall_s=time.perf_counter()-start,home_measured={s:np.asarray(rm.get_joint(ro)[0]).tolist() for s,ro in robots.items()},home_targets={s:q.tolist() for s,q in home.items()})
except BaseException as exc:c.report.update(error=repr(exc),traceback=traceback.format_exc(),frames=c.frames,recovery_wall_s=time.perf_counter()-start);raise
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
