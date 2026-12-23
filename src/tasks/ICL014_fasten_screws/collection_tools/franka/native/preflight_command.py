preflight=[]
tool=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
for i in range(3):
 label='nut'+str(i);p=c.pose(label)[0];bp=c.pose('bolt'+str(i))[0];s='left' if bp[0]<0 else 'right';planner=c.rm.planner[c.robots[s].robot_name];q=Rotation.from_matrix(tool).as_quat();goal=p+[0,0,.09]-tool@np.array([0,0,c.r['tcp_offset_m']]);path=planner.plan_path(c.rm.get_joint(c.robots[s])[0],goal.tolist()+[q[3],*q[:3]],c.robots[s].entity_origin_pose);preflight.append({'nut':label,'arm':s,'goal_hand':goal.tolist(),'status':path['status'],'diagnostics':path.get('diagnostics')})
(RUNTIME/'approach_preflight.json').write_text(json.dumps(preflight,indent=2));print('APPROACH_PREFLIGHT',json.dumps(preflight),flush=True)
