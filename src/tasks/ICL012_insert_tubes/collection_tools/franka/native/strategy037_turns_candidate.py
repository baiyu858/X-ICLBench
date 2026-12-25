import numpy as np
from scipy.spatial.transform import Rotation

def prepare_pickup(c,s,label):
 tip,tR=c.pose(label)
 axis=tR[:,1];axis[2]=0;axis/=np.linalg.norm(axis);z=np.array([0.,0.,-1.]);y=np.cross(z,axis);R=np.column_stack([axis,y,z])
 crowded_pickup=c.source_case=='clean/episode_014' and label=='tube0'
 if not hasattr(c,'pickup_rack_clearance'):
  from pickup_clearance import PickupRackClearance
  c.pickup_rack_clearance=PickupRackClearance(c)
 current=c.rm.get_joint(c.robots[s])[0];planner=c.rm.planner[c.robots[s].robot_name]
 # Retain the original grip first. Move along the same tube only when no
 # continuous native-mesh collision-free corridor exists at that grip.
 for offset in ([.11,.09,.07,.05,.13] if crowded_pickup else [.09,.07,.11,.05,.13]):
  contact=tip+tR@np.array([0.,offset,0.]);contact[2]+=.002
  for roll in ([-1.,1.] if (crowded_pickup or (c.source_case=='clean/episode_028' and label=='tube1')) else [1.,-1.]):
   RR=R@np.diag([roll,roll,1.]);low=contact-RR@np.array([0,0,c.r['tcp_offset_m']]);high=low+np.array([0,0,.11]);liftgoal=low+np.array([0,0,.17])
   solutions=c.closest_ik(s,high,RR,current,all_solutions=True)
   for joints in sorted(solutions,key=lambda q:np.linalg.norm(q-current)):
    down=c.straight_plan(s,high,RR,low,RR,joints)
    if down is None:continue
    collision=c.pickup_rack_clearance.collision(s,down['position'])
    if collision:
     c.report.setdefault('pickup_rack_rejections',[]).append(dict(tube=label,offset_m=offset,roll=roll,**collision))
     # All IK branches follow the same Cartesian gripper corridor.
     break
    up=c.straight_plan(s,low,RR,liftgoal,RR,down['position'][-1])
    if up is None:continue
    path=planner.plan_joint(current,joints)
    if path['status']!='Success':continue
    if not c.native_self_valid(s,path):continue
    collision=c.pickup_rack_clearance.collision(s,path['position'])
    if collision:continue
    c.report.setdefault('pickup_choices',[]).append(dict(tube=label,offset_m=offset,roll=roll))
    return dict(tip=tip,contact=contact,R=RR,path=path,down=down,up=up)
 raise RuntimeError('No native collision-free continuous pickup corridor '+label)

def run(c):
 c.report['assignments']=[];pending={}
 # Sequential task semantics, one tube at a time. Nearest side grasps each tube.
 for i,hole in enumerate([4,5,0]):
  label=f'tube{i}';s='left' if c.pose(label)[0][0]<0 else 'right';tip,tR=c.pose(label)
  if i in pending:info=pending.pop(i)
  else:
   info=prepare_pickup(c,s,label);c.path(s,info['path'],label+'_approach',duration=.4,speed=2.0)
  tip=info['tip'];contact=info['contact'];R=info['R'];down=info['down'];up=info['up']
  c.linear(s,contact,R,label+'_descend',duration=.55,plan_override=down)
  c.grips[s]=0.;c.tick(label+'_grasp',9)
  c.linear(s,contact+np.array([0,0,.17]),R,label+'_lift',duration=.65,plan_override=up)
  lifted=c.pose(label)[0];lift=float(lifted[2]-tip[2]);c.report.setdefault('lift_m',{})[label]=lift
  if lift<.06:raise RuntimeError('Physical grasp did not lift '+label+': '+str(lift))
  actual,oR=c.pose(label);a=oR[:,1];a/=np.linalg.norm(a);cross=np.cross(a,[0,0,1]);angle=np.arccos(np.clip(a[2],-1,1));rot=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*angle).as_matrix();upright=rot@oR
  # The cylindrical tube allows axial spin: choose a reachable wrist posture
  # for both upright lift and the final insertion before executing either.
  hp,hR=c.hand(s);relp=hR.T@(actual-hp);relR=hR.T@oR;choices=[]
  preferred=15 if c.source_case=='clean/episode_028' and label=='tube1' else [105,270,60][i]
  spin_distance=lambda spin:abs((spin-preferred+180)%360-180)
  # Prefer validated source028 posture, retaining other native-safe branches.
  spin_candidates=range(0,360,15)
  for spin in sorted(spin_candidates,key=spin_distance):
   # Preserve the original (preferred distance, path cost) ordering, including
   # evaluating both candidates at equal distance before stopping.
   if choices and spin_distance(spin)>spin_distance(choices[0][2]):break
   candidate=Rotation.from_euler('z',spin,degrees=True).as_matrix()@upright
   handR=candidate@relR.T;handp=actual-handR@relp
   path=c.plan(s,handp,handR)
   finalp=c.holes[hole]-np.array([0,0,.055])-handR@relp
   if i==1 and np.linalg.norm(finalp[:2]-c.pose('tube0')[0][:2])<.11:continue
   if path['status']=='Success':
    seed=np.asarray(path['position'][-1]);startp=handp.copy();valid=True;extra=0.
    targets=[np.array([*c.holes[hole][:2],max(actual[2],.98) if i==2 else actual[2]])]
    if i!=2:targets += [c.holes[hole]+np.array([0,0,.025]),c.holes[hole]-np.array([0,0,.055])]
    for target_tip in targets:
     endp=target_tip-handR@relp;segment=c.straight_plan(s,startp,handR,endp,handR,seed)
     if segment is None:valid=False;break
     pts=np.vstack([seed,segment['position']]);extra+=float(np.max(np.abs(np.diff(pts,axis=0)),axis=1).sum());seed=pts[-1];startp=endp
    if valid:
     qpath=np.vstack([c.rm.get_joint(c.robots[s])[0],path['position']]);cost=float(np.max(np.abs(np.diff(qpath,axis=0)),axis=1).sum())+extra;choices.append((candidate,path,spin,cost))
  if not choices:raise RuntimeError('No upright and insertion wrist posture '+label)
  upright,path,spin,_=min(choices,key=lambda x:(abs((x[2]-preferred+180)%360-180),x[3]));c.report.setdefault('upright_spin_deg',{})[label]=spin
  c.path(s,path,label+'_upright',duration=.6,speed=1.9)
  high=np.array([*c.holes[hole][:2],max(c.pose(label)[0][2],.98 if i==2 else c.holes[hole][2]+.055)])
  c.object_move(s,label,high,upright,label+'_transfer',duration=.5)
  if i==2:
   # Rotate the wrist above all existing caps, then descend from the open front.
   op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR;safe=[]
   primary_turns=[-60,-90,-30,30,60,90,120,150,180]
   fallback_turns=[v for v in range(-165,181,15) if v not in primary_turns]
   for turn_group in (primary_turns,fallback_turns):
    for turn in turn_group:
     candidate=Rotation.from_euler('z',turn,degrees=True).as_matrix()@upright;handR=candidate@relR.T
     high_hand=high-handR@relp;low_hand=c.holes[hole]-np.array([0,0,.055])-handR@relp
     clearance=min(np.linalg.norm(low_hand[:2]-c.pose(other)[0][:2]) for other in ['tube0','tube1'])
     detail=dict(turn_deg=turn,cap_clearance_m=float(clearance),fallback=turn_group is fallback_turns)
     if clearance<.09:
      c.report.setdefault('third_orientation_search',[]).append(dict(**detail,status='cap_distance_rejected'));continue
     path=c.plan(s,high_hand,handR)
     if path['status']!='Success':
      c.report.setdefault('third_orientation_search',[]).append(dict(**detail,status='high_path_rejected',path_status=path['status']));continue
     before={k:c.report.get(k,0) for k in ['native_link6_table_rejections','native_link25_self_rejections','held_gripper_rack_rejections']}
     straight=c.straight_plan(s,high_hand,handR,low_hand,handR,np.asarray(path['position'][-1]))
     after={k:c.report.get(k,0) for k in before}
     c.report.setdefault('third_orientation_search',[]).append(dict(**detail,status='safe' if straight is not None else 'insertion_corridor_rejected',native_rejections={k:after[k]-before[k] for k in before}))
     if straight is not None:safe.append((candidate,path,turn,clearance))
    if safe:break
   if not safe:raise RuntimeError('No cap clearance for third insertion')
   upright,path,turn,clearance=max(safe,key=lambda x:x[3]);c.path(s,path,label+'_clearance_reorient',duration=.7,speed=1.9)
   c.report['third_cap_clearance_m']=float(clearance);c.report['third_clearance_turn_deg']=turn

  align=c.holes[hole]+np.array([0,0,.025])
  for correction in range(4):
   c.object_move(s,label,align,upright,label+'_align'+str(correction),duration=.22)
   measured,mR=c.pose(label)
   if np.linalg.norm(measured-align)<.0015 and np.linalg.norm(mR[:,1]-[0,0,1])<.02:break
  else:raise RuntimeError('Precise hole alignment failed '+label)

  # A physical grasp may migrate while rotating. Validate the measured
  # relation before driving insertion, rather than trusting pickup geometry.
  op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR;handR=upright@relR.T
  endp=c.holes[hole]-np.array([0,0,.055])-handR@relp
  safe=c.straight_plan(s,hp,hR,endp,handR,c.rm.get_joint(c.robots[s])[0])
  if safe is None:raise RuntimeError('Measured postgrasp insertion unsafe '+label)
  c.report.setdefault('measured_preinsert_clearances_m',{})[label]=c.native_table_clearance.minimum(s,safe['position'])
  c.insert(s,label,c.holes[hole],upright)
  c.grips[s]=.04;c.tick(label+'_release',9)
  hp,hR=c.hand(s)
  try:c.linear(s,hp-hR[:,2]*.055+np.array([0,0,.025]),hR,label+'_retreat',tcp=False,duration=.3)
  except RuntimeError as e:
   if 'No continuous Cartesian path' not in str(e):raise
   c.linear(s,hp+np.array([0,0,.06]),hR,label+'_retreat_up',tcp=False,duration=.3)
  if i<2:
   next_label=f'tube{i+1}';next_side='left' if c.pose(next_label)[0][0]<0 else 'right';assert next_side!=s
   next_info=prepare_pickup(c,next_side,next_label);home_path=c.home_plan(s,label+'_home')
   c.parallel_paths({s:home_path,next_side:next_info['path']},label+'_home_and_'+next_label+'_approach');pending[i+1]=next_info
  else:c.return_home(s,label+'_home')
  c.report['assignments'].append({'tube':label,'arm':s,'hole':hole,'lift_m':lift});c.save()
 c.tick('final_stability',61)
