"""Task-local 0.5 mm pair tolerance for conservative planner self spheres only."""
_originals={}
def apply(manager,robots,radius_tolerance_m=.00025):
 assert 0<=radius_tolerance_m<=.00025
 rows=[]
 for side,robot in robots.items():
  planner=manager.planner[robot.robot_name]
  for name in ['motion_planner','motion_planner_batch','ik_solver']:
   solver=getattr(planner,name);kin=getattr(solver,'kinematics',None)
   if kin is None:continue
   config=kin.get_self_collision_config();padding=config.sphere_padding
   pointer=padding.data_ptr()
   if pointer not in _originals:_originals[pointer]=padding.clone()
   padding.copy_(_originals[pointer]-radius_tolerance_m)
   rows.append(dict(arm=side,solver=name,radius_tolerance_m=radius_tolerance_m,pair_tolerance_m=2*radius_tolerance_m,spheres=padding.numel()))
 assert len(rows)>=4
 return dict(rows=rows,scope='planner self-collision spheres only; source geometry, native physics contacts, scene collision and task acceptance unchanged')
