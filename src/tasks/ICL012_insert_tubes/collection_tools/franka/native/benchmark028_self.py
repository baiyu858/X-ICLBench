from pathlib import Path
from types import SimpleNamespace
import json,numpy as np
from self_clearance import NativeLink25SelfClearance
p=Path(__file__).resolve().parent.parent
c=SimpleNamespace(TASK=p,robots={'left':SimpleNamespace(entity_origin_pose=[-.35,-.45,.765,.70710678,0,0,.70710678]),'right':SimpleNamespace(entity_origin_pose=[.35,-.45,.765,.70710678,0,0,.70710678])},grips={'left':.04,'right':0.},rack_repair={'static_collision_proxies':[]})
checker=NativeLink25SelfClearance(c)
import time
started=time.monotonic()
checks=[]
for attempt,indices in [('clean_episode_028_20261119T091641Z',[450,487,490,505]),('clean_episode_028_20261119T081303Z',[524,600,690])]:
 rows=[json.loads(line) for line in (p/'attempts'/attempt/'task_trace.jsonl').read_text().splitlines()]
 for index in indices:
  row=rows[index];item={'attempt':attempt,'frame':index,'phase':row['phase'],'target_collision':checker.collision('right',[row['joint_targets_rad']['right']]),'measured_collision':checker.collision('right',[row['measured_arm_joints_rad']['right']])};checks.append(item);print(item,flush=True)
(p/'reports/layout028_offline_self_regression.json').write_text(json.dumps(checks,indent=2))
assert checks[3]['target_collision'] is not None
assert all(x['target_collision'] is None for x in checks[4:])

print('NATIVE_SELF_CHECK_REGRESSION_WALL_S',time.monotonic()-started)
