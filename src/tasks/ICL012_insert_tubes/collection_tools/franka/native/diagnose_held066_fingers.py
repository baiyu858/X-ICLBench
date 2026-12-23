import importlib.util,json,numpy as np
spec=importlib.util.spec_from_file_location('pickup_clearance_actual',TASK/'code/pickup_clearance.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
assert c.source_case=='clean/episode_066' and not c.capture
checker=module.PickupRackClearance(c);side='left';measured=c.rm.get_joint(c.robots[side])[0];fingers=np.asarray(c.rm.get_end_effector_real_val(c.robots[side])[0],dtype=float)
report={'source':c.source_case,'motor_motion_frames':0,'finger_target_each_m':c.grips[side],'measured_finger_positions_m':fingers.tolist(),'checks':[]}
for kind,joints in [('measured',measured),('commanded',c.targets[side])]:
 report['checks'].append({'joint_kind':kind,'zero_opening_collision':checker.collision(side,[joints],finger_opening=0.),'measured_opening_collision':checker.collision(side,[joints])})
(TASK/'reports/layout066_measured_finger_rack_regression.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
