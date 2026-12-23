"""Bounded actual-physics response probe; no object pose writes or media."""
assert not c.capture
import types
out=TASK/'runtime/diagnosis_entry_response';out.mkdir(exist_ok=False)
c.out=out;c.report={'diagnosis':True,'source':effective['delivery_relative']};c.diagnostic_mode=True;c.diagnostic_trace=(out/'trajectory.jsonl').open('x')
side='left' if c.pose('bolt0')[0][0]<0 else 'right';rows=[]
def snap(tag):
 hp,hr=c.hand(side);np_,nr=c.pose('nut0');q=np.asarray(rm.get_joint(robots[side])[0]);base=np.asarray(robots[side].entity_origin_pose);fp,fr=c.fk.fk(q,base);tp,tr=c.fk.fk(c.targets[side],base)
 row={'tag':tag,'frame':c.frames,'metric':c.metric(0),'hand':hp.tolist(),'q':q.tolist(),'target_q':c.targets[side].tolist(),'hand_relative_nut':(hr.T@(np_-hp)).tolist(),'tracking_hand_m':float(np.linalg.norm(tp-hp)),'fk_measured_m':float(np.linalg.norm(fp-hp)),'tracking_rotation_rad':float(Rotation.from_matrix(tr@hr.T).magnitude())};rows.append(row);(out/'response.json').write_text(json.dumps(rows,indent=2));return row
try:
 snap('initial');c.tick('diagnosis_hold',30);snap('after_hold_1s')
 hp,hr=c.hand(side);np_,nr=c.pose('nut0');bp,br=c.pose('bolt0');delta=np.r_[bp[:2]-np_[:2],0.];delta*=min(1,.002/max(np.linalg.norm(delta),1e-12));seed=np.asarray(rm.get_joint(robots[side])[0]);q=c.fk.solve(seed,hp+delta,hr,np.asarray(robots[side].entity_origin_pose));pred=c.fk.fk(q,np.asarray(robots[side].entity_origin_pose))[0]
 c.report['correction_command']={'delta':delta.tolist(),'predicted_hand_delta':(pred-hp).tolist(),'ik_residual_m':float(np.linalg.norm(pred-hp-delta))};c.save()
 c.local(side,hp+delta,hr,'diagnosis_xy_only',duration=.3);snap('xy_command_end');c.tick('diagnosis_xy_hold',30);snap('xy_after_hold')
finally:
 c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
