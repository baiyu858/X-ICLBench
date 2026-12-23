import importlib.util,sys,json,numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(TASK/'code'))
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
for name in ('table_clearance','pickup_clearance','self_clearance'):sys.modules[name]=load_local(name)
controller=load_local('control');c=controller.Control(globals());c.reset('clean/episode_063');c.env.sim.sim.forward();c.env.render();c.grips['left']=.025
checker=sys.modules['pickup_clearance'].PickupRackClearance(c);side='left';tip,tubeR=c.pose('tube2');axis=tubeR[:,1].copy();axis[2]=0;axis/=np.linalg.norm(axis);down=np.array([0.,0.,-1.]);baseR=np.column_stack([axis,np.cross(down,axis),down]);current=c.rm.get_joint(c.robots[side])[0];rows=[]
native_home=checker.poses(side,current)['panda_hand'];actual_home=c.hand(side)
for height in (.002,.006,.010,.014):
 contact=tip+tubeR@np.array([0.,.09,0.]);contact[2]=tip[2]+height;orientation=baseR@Rotation.from_euler('x',-25,degrees=True).as_matrix();low=contact-orientation@np.array([0,0,c.r['tcp_offset_m']]);high=low+np.array([0,0,.11]);solutions=c.closest_ik(side,high,orientation,current,all_solutions=True)
 for seed in sorted(solutions,key=lambda q:np.linalg.norm(q-current))[:3]:
  path=c.straight_plan(side,high,orientation,low,orientation,seed)
  if path is None:continue
  end=checker.poses(side,path['position'][-1])['panda_hand'];rows.append({'height_m':height,'desired_hand_m':low.tolist(),'native_fk_hand_m':end[:3,3].tolist(),'fk_position_error_m':float(np.linalg.norm(end[:3,3]-low)),'fk_rotation_error_rad':float(Rotation.from_matrix(end[:3,:3]@orientation.T).magnitude()),'table_collision':checker.collision_table(side,path['position']),'rack_collision':checker.collision(side,path['position'])})
report={'native_home_m':native_home[:3,3].tolist(),'actual_home_m':actual_home[0].tolist(),'native_home_rotation_error_rad':float(Rotation.from_matrix(native_home[:3,:3]@actual_home[1].T).magnitude()),'checks':rows};(TASK/'reports/layout063_pickup_fk_diagnostic.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
