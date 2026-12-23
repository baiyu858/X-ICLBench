assert not c.capture
qualified=TASK/'runtime/qualification/clean/episode003';assert str(c.out)==str(qualified)
prior=json.loads((qualified/'result.json').read_text());assert c.frames==prior['frames'] and not prior['accepted']
(qualified/'failed_before_segmented_feedback.json').write_text(json.dumps(prior,indent=2));c.report.pop('error',None);c.report.pop('traceback',None);c.report['segmented_feedback_recovery']={'prefix_frames':c.frames,'prefix_sha256':hashlib.sha256((qualified/'trajectory.jsonl').read_bytes()).hexdigest(),'policy_sha256':hashlib.sha256((TASK/'code/feedback_strategy_v2.py').read_bytes()).hexdigest(),'reason':'First260degree open-loop stroke slipped nut2; lift/reseat physically, then measure each30degree segment','source_pose_edits':0}
c.diagnostic_mode=True;c.diagnostic_trace=(qualified/'trajectory.jsonl').open('a');start=time.perf_counter()
try:
 policy=hotload.load('feedback_policy',TASK/'code/feedback_strategy_v2.py');side='right';before=c.pose('nut2')[0].copy();hp,hr=c.hand(side);c.line_hand(side,hp+[0,0,.025],hr,'nut2_reseat_lift',speed=.08);c.tick('nut2_reseat_lift_settle',12)
 if c.pose('nut2')[0][2]-before[2]<.015:raise RuntimeError('Physical grasp did not lift nut2 for measured reseat')
 hp,hr=c.hand(side);np_,nr=c.pose('nut2');rel=hr.T@(np_-hp);relrot=hr.T@nr;yaw=np.arctan2(nr[1,0],nr[0,0]);tool=Rotation.from_rotvec([0,0,yaw]).as_matrix()@relrot.T;bp,br=c.pose('bolt2');entry=np.r_[bp[:2],c.box('bolt2')[1][2]-c.bounds['nut2'][0][2]-.0035];above=entry+[0,0,.02]
 c.move(side,above-tool@rel,tool,'nut2_reseat_air',tcp=False);c.tick('nut2_reseat_air_settle',18)
 for _ in range(3):
  hp,hr=c.hand(side);np_,nr=c.pose('nut2');delta=above-np_
  if np.linalg.norm(delta)<.0005:break
  c.local(side,hp+delta,tool,'nut2_reseat_air_center',duration=.25);c.tick('nut2_reseat_air_center_settle',12)
 hp,hr=c.hand(side);np_,nr=c.pose('nut2');rel=hr.T@(np_-hp);c.line_hand(side,entry-tool@rel,tool,'nut2_reseat_entry',speed=.05);c.tick('nut2_reseat_entry_settle',18)
 policy.finish_pair(c,2,tool)
 for s in robots:c.grips[s]=.04;hotload.load('routing',TASK/'code/routing.py').home(c,s,'both_arms_home_'+s)
 c.tick('final_stable',60);c.report.update(accepted=True,scene_isolation_version=2,final_pairs=[c.metric(i) for i in range(3)],frames=c.frames,duration_s=c.frames/30,recovery_wall_s=time.perf_counter()-start,home_measured={s:np.asarray(rm.get_joint(ro)[0]).tolist() for s,ro in robots.items()},home_targets={s:q.tolist() for s,q in home.items()})
except BaseException as exc:c.report.update(error=repr(exc),traceback=traceback.format_exc(),frames=c.frames,recovery_wall_s=time.perf_counter()-start);raise
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
