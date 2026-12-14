"""Bound additional planning padding; keep all physical geometry and collision pairs."""
import torch

def install(c):
 report=[];seen=set()
 for side,robot in c.robots.items():
  p=c.rm.planner[robot.robot_name]
  while hasattr(p,'wrapped'):p=p.wrapped
  roots=[p.motion_planner,p.motion_planner_batch,p.ik_solver]
  for root in roots:
   candidates=[root,getattr(root,'core',None),getattr(root,'seed_ik_solver',None)]
   for parent in list(candidates):
    if parent is not None:
     candidates.extend(getattr(parent,n,None) for n in ['ik_solver','trajopt_solver','graph_planner'])
   for solver in candidates:
    if solver is None or not hasattr(solver,'kinematics'):continue
    cfg=solver.kinematics.config.self_collision_config
    if cfg is None or cfg.sphere_padding.data_ptr() in seen:continue
    seen.add(cfg.sphere_padding.data_ptr());before=cfg.sphere_padding.clone();cfg.sphere_padding.clamp_(max=.005)
    report.append({'arm':side,'solver':type(solver).__name__,'sphere_count':int(before.numel()),'before_max_m':float(before.max()),'after_max_m':float(cfg.sphere_padding.max()),'changed_spheres':int(torch.count_nonzero(before!=cfg.sphere_padding))})
 assert any(x['arm']=='left' for x in report) and any(x['arm']=='right' for x in report),report
 c.planning_clearance_policy={'additional_self_collision_padding_cap_m':.005,'physical_geometry_unchanged':True,'collision_pairs_unchanged':True,'sphere_radii_unchanged':True,'install':report}
 return c.planning_clearance_policy
