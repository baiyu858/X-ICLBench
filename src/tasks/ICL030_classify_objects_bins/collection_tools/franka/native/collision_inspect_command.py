assert not c.capture
p=c.rm.planner[c.robots['left'].robot_name]
while hasattr(p,'wrapped'):p=p.wrapped
print('PLANNER_ATTRS',list(p.motion_planner.__dict__),flush=True)
print('IK_ATTRS',list(p.ik_solver.__dict__),flush=True)
print('MODEL',p.scene_model,flush=True)
