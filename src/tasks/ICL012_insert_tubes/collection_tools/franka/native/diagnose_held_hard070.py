import json,numpy as np
assert c.source_case=='hard/episode070' and not c.capture
side='left';checks=[]
for kind,q in [('measured',c.rm.get_joint(c.robots[side])[0]),('commanded',c.targets[side])]:
 checks.append({'kind':kind,'joints_rad':np.asarray(q).tolist(),'rack':c.pickup_rack_clearance.collision(side,[q]),'other_tubes':c.pickup_rack_clearance.collision_other_tubes(side,[q],'tube0'),'gripper_table':c.pickup_rack_clearance.collision_table(side,[q]),'link6_table_m':c.native_table_clearance.minimum(side,[q]),'link25_self':c.native_self_clearance.collision(side,[q])})
report={'source':c.source_case,'checks':checks,'motor_motion_frames':0,'tube_state':c.state('tube0'),'hole':c.holes[9].tolist()};(TASK/'reports/hard070_insert0_geometry.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
