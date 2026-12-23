# Initialization only, outside recording. Reuse the same scene and rigid bodies.
import torch,json
from franka_config import apply_native_home
assert not c.capture
c.held=None
apply_native_home(c.env,c.common,['left','right'])
for s in c.robots:c.targets[s]=c.home[s].copy();c.grips[s]=.04
for group in c.layout['Rigid'].values():
 for inst in group:
  obj=c.rigid[inst['label']]
  obj.set_world_pose(torch.tensor(inst['default_pos'],dtype=torch.float32),torch.tensor(inst['default_ori'],dtype=torch.float32))
  obj.set_linear_velocity(torch.zeros(3));obj.set_angular_velocity(torch.zeros(3))
c.frames=0;c.step=0
if hasattr(c,'out'):del c.out
c.tick('source_reset_settle',18)
(c.TASK/'reports/pilot_reset_last.json').write_text(json.dumps({'outside_recording':True,'source':c.effective['source_episode'],'states':c.state()},indent=2))
print('SOURCE_RESET_IN_SAME_SCENE',flush=True)
