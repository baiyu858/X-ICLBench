from pathlib import Path
import json,math,sys
B=Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116');p=B/'plan/pilot_scene.json';s=json.loads(p.read_text())
r=dict(produce_green=.058,produce_yellow=.062,plate_bottom=.102,plate_top=.102,round_blue=.046,round_green=.046,block_red_1=.026,block_red_2=.026,block_green=.037,block_blue=.040,sponge=.104)
objects={o['name']:o for o in s['objects']};names=[n for n in objects if n!='sponge'];deps={n:set() for n in names};edges=[]
for n in names:
 for other in names:
  if n==other:continue
  distance=math.dist(objects[n]['goal_xy'],objects[other]['initial'][:2])
  if distance<r[n]+r[other]+.039:
   deps[n].add(other);edges.append(dict(move_first=other,then=n,goal_to_initial_distance_m=distance))
deps['plate_top'].add('plate_bottom')
order=[]
while len(order)<len(names):
 available=[n for n in names if n not in order and deps[n].issubset(order)]
 if not available:raise RuntimeError('Cyclic destination occupancy requires a separate staging placement: '+str(deps))
 order.append(available[0])
report=dict(ordered_objects=order,dependencies=edges,initial_and_goal_positions_unchanged=True,physical_validation_pending=True)
print(json.dumps(report,indent=2))
if '--apply' in sys.argv:
 backup=B/'control/pilot_scene_before_destination_order.json'
 if not backup.exists():backup.write_text(p.read_text())
 s['objects']=[objects[n] for n in order]+[objects['sponge']]
 s['destination_occupancy_order']=report
 p.write_text(json.dumps(s,indent=2));(B/'control/destination_occupancy_order.json').write_text(json.dumps(report,indent=2))
 for d in ('logs','jobs','leases','attempts','review'):(B/d).mkdir(exist_ok=True)
