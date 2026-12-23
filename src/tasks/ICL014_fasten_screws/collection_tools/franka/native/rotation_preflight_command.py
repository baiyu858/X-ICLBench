from scipy.spatial.transform import Rotation
s='right';hp,hr=c.hand(s);np_,nr=c.pose('nut0');rel=hr.T@(np_-hp);seed=np.asarray(rm.get_joint(robots[s])[0]);base=np.asarray(robots[s].entity_origin_pose);tests=[]
for deg in range(5,121,5):
 rotation=Rotation.from_rotvec([0,0,-np.radians(deg)]).as_matrix()@hr;goal=np_-[0,0,.003*deg/360]-rotation@rel
 try:
  q=c.fk.solve(seed,goal,rotation,base);path=rm.planner[robots[s].robot_name].plan_joint(seed,q);tests.append({'deg':deg,'status':path['status'],'max_joint_step':float(np.max(np.abs(q-seed)))});seed=q
  if path['status']!='Success':break
 except Exception as e:tests.append({'deg':deg,'error':str(e)});break
(RUNTIME/'rotation_preflight.json').write_text(json.dumps(tests,indent=2));print('ROTATION_PREFLIGHT',json.dumps(tests),flush=True)
