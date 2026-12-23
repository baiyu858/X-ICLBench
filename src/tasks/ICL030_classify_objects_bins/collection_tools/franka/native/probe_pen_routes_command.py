import importlib,json
import strategy
importlib.reload(strategy)
assert not c.capture
c.preflight_only=True;results=[]
try:
 for shift in [0,.04,.08,.12]:
  c.planning_pose_offsets={'cat1_1':[0,shift,0]};c.report={}
  strategy.run(c,labels=['cat1_1'],arms={'cat1_1':'right'})
  d=json.loads((c.TASK/'reports/route_preflight_probe.json').read_text());d['hypothetical_pen_y_offset_m']=shift;results.append(d)
  if d['passed']:break
finally:
 c.preflight_only=False;c.planning_pose_offsets={}
(c.TASK/'reports/pen_full_route_probe.json').write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True)
