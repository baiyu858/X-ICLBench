assert not c.capture
qualified=TASK/'runtime/qualification/clean/episode003';assert str(c.out)==str(qualified)
prior=json.loads((qualified/'result.json').read_text());assert c.frames==prior['frames'] and not prior['accepted'];(qualified/'failed_before_wrist_reset.json').write_text(json.dumps(prior,indent=2))
c.report.pop('error',None);c.report.pop('traceback',None);c.report['wrist_reset_recovery']={'prefix_frames':c.frames,'prefix_sha256':hashlib.sha256((qualified/'trajectory.jsonl').read_bytes()).hexdigest(),'reason':'Consumed wrist range from failed open-loop stroke; reorient in free air while retaining nut, then reseat','object_pose_writes':0}
c.diagnostic_mode=True;c.diagnostic_trace=(qualified/'trajectory.jsonl').open('a');start=time.perf_counter()
try:
 side='right';hp,hr=c.hand(side);c.line_hand(side,hp+[0,0,.025],hr,'nut2_range_reset_lift',speed=.08);c.tick('nut2_range_reset_lift_settle',12)
 hp,hr=c.hand(side);np_,nr=c.pose('nut2');rel=hr.T@(np_-hp);seed=np.asarray(rm.get_joint(robots[side])[0]);paths=[];achieved=0.
 for angle in np.linspace(np.radians(5),np.radians(180),36):
  rot=Rotation.from_rotvec([0,0,angle]).as_matrix()@hr
  try:path,q=c.contact_plan(side,seed,np_-rot@rel,rot)
  except RuntimeError:break
  paths.extend(path['position']);seed=q;achieved=angle
 if achieved<np.radians(60):raise RuntimeError('Insufficient verified rotation range for free-air wrist reset')
 c.run_path(side,{'status':'Success','position':paths},'nut2_range_reset_rotate',duration=max(.4,achieved/3));c.tick('nut2_range_reset_air_settle',12)
 hp,hr=c.hand(side);np_,nr=c.pose('nut2');rel=hr.T@(np_-hp);relrot=hr.T@nr;yaw=np.arctan2(nr[1,0],nr[0,0]);tool=Rotation.from_rotvec([0,0,yaw]).as_matrix()@relrot.T;bp,br=c.pose('bolt2');entry=np.r_[bp[:2],c.box('bolt2')[1][2]-c.bounds['nut2'][0][2]-.0035];above=entry+[0,0,.02]
 c.line_hand(side,above-tool@rel,tool,'nut2_range_reset_center');c.tick('nut2_range_reset_center_settle',18)
 hp,hr=c.hand(side);np_,nr=c.pose('nut2');rel=hr.T@(np_-hp);c.line_hand(side,entry-tool@rel,tool,'nut2_range_reset_entry',speed=.05);c.tick('nut2_range_reset_entry_settle',18)
 c.report['wrist_reset_recovery']['degrees']=float(np.degrees(achieved));c.save();policy=hotload.load('feedback_policy',TASK/'code/feedback_strategy_v2.py');policy.finish_pair(c,2,tool)
 for s in robots:c.grips[s]=.04;hotload.load('routing',TASK/'code/routing.py').home(c,s,'both_arms_home_'+s)
 c.tick('final_stable',60);c.report.update(accepted=True,scene_isolation_version=2,final_pairs=[c.metric(i) for i in range(3)],frames=c.frames,duration_s=c.frames/30,recovery_wall_s=time.perf_counter()-start,home_measured={s:np.asarray(rm.get_joint(ro)[0]).tolist() for s,ro in robots.items()},home_targets={s:q.tolist() for s,q in home.items()})
except BaseException as exc:c.report.update(error=repr(exc),traceback=traceback.format_exc(),frames=c.frames,recovery_wall_s=time.perf_counter()-start);raise
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
