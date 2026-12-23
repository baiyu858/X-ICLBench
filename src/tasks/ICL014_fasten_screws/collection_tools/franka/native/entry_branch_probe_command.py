assert not c.capture
from scipy.spatial.transform import Rotation
side='left' if c.pose('bolt0')[0][0]<0 else 'right';tool=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
hp,hr=c.hand(side);np_,nr=c.pose('nut0');bp,br=c.pose('bolt0');rel=hr.T@(np_-hp);entry=np.r_[bp[:2],c.box('bolt0')[1][2]-c.bounds['nut0'][0][2]-.002];goal=entry-tool@rel;n=max(1,int(np.ceil(np.linalg.norm(goal-hp)/.012)));goals=[hp+(goal-hp)*i/n for i in range(1,n+1)];seed=np.asarray(rm.get_joint(robots[side])[0]);saved=copy.deepcopy(c.report)
contact_module=hotload.load('entry_contact_probe',TASK/'code/contact_kinematics.py');report={'side':side,'entry_nut_goal':entry.tolist(),'remaining_hand_goal':goal.tolist(),'remaining_waypoints':[p.tolist() for p in goals]}
try:
 prepared_entry=contact_module.prepare_push(c,side,goals,tool,seed);report.update(passed=True,paths=[{'status':p['status'],'points':len(p['position']),'max_joint_delta':float(np.max(np.abs(np.asarray(p['position'])-seed)))} for p,g in prepared_entry]);report['preflight']=c.report.get('closure_preflight')
except Exception as exc:report.update(passed=False,error=str(exc))
c.report=saved;(RUNTIME/'entry_branch_probe.json').write_text(json.dumps(report,indent=2));print('ENTRY_BRANCH_PROBE',json.dumps(report),flush=True)
