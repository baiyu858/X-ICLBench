"""Collision-checked graph fallback for free-space return between IK branches."""
import time,numpy as np

def joint_path(c,side,goal):
 wrapper=c.rm.planner[c.robots[side].robot_name];seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);path=wrapper.plan_joint(seed,goal)
 if path['status']=='Success':return path
 p=wrapper
 while hasattr(p,'wrapped'):p=p.wrapped
 began=time.perf_counter()
 if not hasattr(p,'_free_space_graph_planner'):
  from curobo.motion_planner import MotionPlanner
  prior=p.use_graph_planner;p.use_graph_planner=True
  try:cfg=p._build_motion_planner_cfg(1)
  finally:p.use_graph_planner=prior
  assert cfg.graph_planner_config is not None
  p._free_space_graph_planner=MotionPlanner(cfg)
  p._free_space_graph_planner.warmup(enable_graph=True,num_warmup_iterations=1)
 result=p._free_space_graph_planner.plan_cspace(current_state=p._build_joint_state(seed),goal_state=p._build_joint_state(goal),max_attempts=5,enable_graph_attempt=0)
 c.report.setdefault('free_space_graph_recoveries',[]).append({'frame':c.frames,'side':side,'wall_s':time.perf_counter()-began,'success':False if result is None else p._is_success(result.success),'original_failure':path.get('diagnostics')});c.save()
 if result is None or not p._is_success(result.success):return path
 traj=result.get_interpolated_plan();positions=p._extract_trajectory(traj.position,batched=False,traj_joint_names=traj.joint_names)
 return {'status':'Success','position':positions}

def home(c,side,phase):
 wrapper=c.rm.planner[c.robots[side].robot_name]
 seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);path=wrapper.plan_joint(seed,c.home[side])
 if path['status']=='Success':return c.run_path(side,path,phase)
 # The executed route provides a collision-checked way back across redundant
 # IK branches. Replan bounded reverse sections with the gripper fully open.
 assert c.grips[side]>=.035
 history=np.asarray(c.motion_history[side]).copy();assert len(history)>0
 cursor=len(history)-1;segments=0
 while cursor>0:
  found=None
  for jump in (30,15,5,1):
   at=max(0,cursor-jump);goal=history[at]
   trial=wrapper.plan_joint(np.asarray(c.rm.get_joint(c.robots[side])[0]),goal)
   if trial['status']=='Success':found=(at,trial);break
  if found is None:raise RuntimeError('No collision-checked reverse home section '+side)
  cursor,path=found;c.run_path(side,path,phase+'_reverse',settle=False);segments+=1
  direct=wrapper.plan_joint(np.asarray(c.rm.get_joint(c.robots[side])[0]),c.home[side])
  if direct['status']=='Success':
   c.report.setdefault('reverse_home_recoveries',[]).append({'side':side,'segments':segments,'frame':c.frames});c.save();return c.run_path(side,direct,phase)
 raise RuntimeError('No collision-checked reverse home completion '+side)
