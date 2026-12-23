s='right';planner=c.rm.planner[c.robots[s].robot_name];bounds=planner.ik_solver.kinematics.get_joint_limits().position.detach().cpu().numpy();c.targets[s]=np.clip(c.rm.get_joint(c.robots[s])[0],bounds[0]+.02,bounds[1]-.02);c.tick('physical_limit_margin',25)
path=planner.plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]);c.path(s,path,'right_home_margin',duration=.3,speed=2.0);c.tick('stable',61)
print('RIGHT_PHYSICAL_SUCCESS',json.dumps(c.state('tube1')),flush=True)
