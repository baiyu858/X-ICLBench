from planner_boundary import LOWER,UPPER
s='left' if c.pose('bolt0')[0][0]<0 else 'right';base=np.asarray(robots[s].entity_origin_pose);q=np.asarray(rm.get_joint(robots[s])[0]);hp,hr=c.hand(s);np_,nr=c.pose('nut0');bp,br=c.pose('bolt0');tool=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
report={'q':q.tolist(),'lower_margin':(q-LOWER).tolist(),'upper_margin':(UPPER-q).tolist(),'current_hand':hp.tolist(),'nut':c.metric(0),'goals':[]}
for shift in [[0,0,-.002],[0,0,-.004],[0,0,-.008],[0,-.01,-.002],[0,.01,-.002]]:
 goal=hp+shift
 try:
  q2=c.fk.solve(q,goal,tool,base);fp,fr=c.fk.fk(q2,base);report['goals'].append({'shift':shift,'residual':(fp-goal).tolist(),'q':q2.tolist(),'lower_margin':(q2-LOWER).tolist()})
 except RuntimeError as exc:report['goals'].append({'shift':shift,'error':str(exc)})
(RUNTIME/'contact_reach_probe.json').write_text(json.dumps(report,indent=2))
