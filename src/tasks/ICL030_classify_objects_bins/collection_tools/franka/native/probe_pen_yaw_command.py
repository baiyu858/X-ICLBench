import importlib,json,numpy as np
import strategy
importlib.reload(strategy)
assert not c.capture
c.preflight_only=True;results=[];c.grasp_deltas=[0,np.pi]
try:
 for yaw in [np.pi/6,-np.pi/6,np.pi/3,-np.pi/3,np.pi/2]:
  c.planning_yaw_offsets={'cat1_1':yaw};c.report={}
  strategy.run(c,labels=['cat1_1'],arms={'cat1_1':'left'})
  d=json.loads((c.TASK/'reports/route_preflight_probe.json').read_text());d['hypothetical_pen_yaw_offset_rad']=yaw;results.append(d)
  if d['passed']:break
finally:
 c.preflight_only=False;c.planning_yaw_offsets={};del c.grasp_deltas
(c.TASK/'reports/pen_yaw_full_route_probe.json').write_text(json.dumps(results,indent=2));print(json.dumps([{'yaw':d['hypothetical_pen_yaw_offset_rad'],'passed':d['passed']} for d in results]),flush=True)
