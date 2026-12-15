probe=[]
for count in [0,30,60]:
 if count:c.tick('diagnostic_tracking_hold',count)
 actual=np.array(rm.get_joint(robots['right'])[0]);hp,hr=c.hand('right');tp,tr=c.fk.fk(c.targets['right'],np.asarray(robots['right'].entity_origin_pose));probe.append({'wait_frames':count,'actual_joint':actual.tolist(),'target_joint':c.targets['right'].tolist(),'joint_max_error':float(np.max(abs(actual-c.targets['right']))),'actual_hand':hp.tolist(),'commanded_hand_fk':tp.tolist(),'hand_position_error':float(np.linalg.norm(hp-tp)),'nut_metric':c.metric(0)})
(RUNTIME/'tracking_probe.json').write_text(json.dumps(probe,indent=2));print('TRACKING_PROBE',json.dumps(probe),flush=True)
