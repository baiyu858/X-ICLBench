import json,numpy as np
assert c.source_case=='clean/episode_072' and not c.capture
side='left';rows=[]
for k in range(30):
 c.tick('diagnostic_endpoint_convergence',1)
 rows.append({'extra_frames':k+1,'error_rad':float(np.max(np.abs(c.rm.get_joint(c.robots[side])[0]-c.targets[side]))),'joints_rad':c.rm.get_joint(c.robots[side])[0].tolist()})
report={'source':c.source_case,'rows':rows};(TASK/'reports/layout072_reorient_convergence.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
