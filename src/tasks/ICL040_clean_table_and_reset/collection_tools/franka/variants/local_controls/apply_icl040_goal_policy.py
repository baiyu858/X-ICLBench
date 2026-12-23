from pathlib import Path
import json,hashlib,time,math
from icl040_goal_workspace_policy import apply,allowed
B=Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116')
manifestpath=B/'plan/candidate_manifest.json';manifest=json.loads(manifestpath.read_text())
backup=B/'control/goals_before_workspace_policy_20261117.json'
paths=[Path(e['scene']) for e in manifest['entries']]+[B/'plan/pilot_scene.json']
before={str(p):{o['name']:o['goal_xy'] for o in json.loads(p.read_text())['objects']} for p in paths}
if not backup.exists():backup.write_text(json.dumps(dict(time=time.time(),goals=before,previous_manifest=manifest),indent=2))
for p in paths:
 s=json.loads(p.read_text());initial=[o['initial'] for o in s['objects']];apply(s)
 assert initial==[o['initial'] for o in s['objects']]
 for o in s['objects']:
  base=[-.35,-.45] if o['arm']=='left' else [.35,-.45]
  assert math.dist(o['goal_xy'],base)<.80
 s['layout_revision']='firstframe47_random28_safe_v2_goal_workspace_v1'
 p.write_text(json.dumps(s,indent=2))
for e in manifest['entries']:e['scene_sha256']=hashlib.sha256(Path(e['scene']).read_bytes()).hexdigest()
manifest.update(goal_workspace_revision='exclude_arm_front_goal_boundary_v1',formal_collection_enabled=False)
manifestpath.write_text(json.dumps(manifest,indent=2))
for d in ('logs','leases','jobs','attempts'):(B/d).mkdir(exist_ok=True)
print(json.dumps(dict(updated_candidates=75,updated_pilot=True,pepper_goal_xy=[.36,0.0],physical_validation_pending=True)))
