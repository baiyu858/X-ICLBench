import json,numpy as np
assert c.source_case=='clean/episode_062' and not c.capture
side='right';report={'source':c.source_case,'motor_motion_frames':0,'finger_positions_m':np.asarray(c.rm.get_end_effector_real_val(c.robots[side])[0]).tolist(),'checks':[]}
for kind,joints in [('measured',c.rm.get_joint(c.robots[side])[0]),('commanded',c.targets[side])]:report['checks'].append({'kind':kind,'gripper_other_tube_collision':c.pickup_rack_clearance.collision_other_tubes(side,[joints],'tube1'),'gripper_rack_collision':c.pickup_rack_clearance.collision(side,[joints])})
(TASK/'reports/layout062_second_insert_neighbor_geometry.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
