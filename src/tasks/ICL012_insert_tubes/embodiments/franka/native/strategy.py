import numpy as np
from scipy.spatial.transform import Rotation

# Only motor-qualified per-source repairs are added here. Diagnostic policies
# are attached to a private Control instance, never to an active batch entry.
SOURCE_REPAIRS = {'clean/episode_051': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'rolls': {'tube1': -1}}, 'clean/episode_065': {'order': ['tube2', 'tube1', 'tube0'], 'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'measured_transfer_fallback': True}, 'clean/episode_068': {'order': ['tube2', 'tube1', 'tube0'], 'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'measured_transfer_fallback': True}, 'clean/episode_063': {'order': ['tube2', 'tube1', 'tube0'], 'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube2': 30}, 'rolls': {'tube2': -1}, 'offset_candidates_m': {'tube2': [0.09]}, 'measured_transfer_fallback': True}, 'clean/episode_064': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube1': -30}, 'offset_candidates_m': {'tube1': [0.09]}, 'measured_transfer_fallback': True}, 'clean/episode_066': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube0': -15}, 'offset_candidates_m': {'tube0': [0.09]}, 'insertion_dither_m': {'tube0': 0.002}, 'measured_transfer_fallback': True, 'rolls': {'tube0': -1}}, 'hard/episode004': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube0': -15}, 'offset_candidates_m': {'tube0': [0.09]}, 'rolls': {'tube0': -1}, 'measured_transfer_fallback': True}, 'hard/episode018': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube1': -30}, 'offset_candidates_m': {'tube1': [0.09]}, 'measured_transfer_fallback': True}, 'hard/episode032': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube2': -30}, 'offset_candidates_m': {'tube2': [0.09]}, 'measured_transfer_fallback': True}, 'clean/episode_062': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'rolls': {'tube0': -1, 'tube1': -1}, 'pose_translation_m': {'tube0': [0.012774514739695911, 0.02714427698733735, 0.0]}, 'measured_transfer_fallback': True, 'holes': [4, 2, 0]}, 'clean/episode_055': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'rolls': {'tube0': -1}, 'measured_transfer_fallback': True}, 'clean/episode_042': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'pose_translation_m': {'tube0': [0.01, 0.01732050807568877, 0], 'tube2': [-0.01, -0.01732050807568877, 0]}, 'measured_transfer_fallback': True}, 'clean/episode_056': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'rolls': {'tube0': -1}, 'pose_translation_m': {'tube0': [0.015, -0.02598076211353316, 0]}, 'measured_transfer_fallback': True}, 'clean/episode_072': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube1': -30, 'tube2': -30}, 'offset_candidates_m': {'tube1': [0.09], 'tube2': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode008': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'rolls': {'tube0': -1}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode010': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube1': -30}, 'offset_candidates_m': {'tube1': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode012': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube2': -30}, 'offset_candidates_m': {'tube2': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode033': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube2': -30, 'tube1': -30}, 'offset_candidates_m': {'tube2': [0.09], 'tube1': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode034': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube1': -30}, 'offset_candidates_m': {'tube1': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode070': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube1': -30}, 'offset_candidates_m': {'tube1': [0.09]}, 'measured_transfer_fallback': True, 'holes': [4, 2, 0]}, 'hard/episode071': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube2': -30}, 'offset_candidates_m': {'tube2': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}, 'hard/episode074': {'settle_frames': 90, 'openings': {'tube0': 0.025, 'tube1': 0.025, 'tube2': 0.025}, 'yaw_offsets_deg': {'tube2': -30}, 'offset_candidates_m': {'tube2': [0.09]}, 'measured_transfer_fallback': True, 'holes': [9, 2, 0]}}

def source_policy(c):
 return getattr(c,'repair_policy',SOURCE_REPAIRS.get(c.source_case,{}))

def prepare_pickup(c,s,label):
 c.grips[s]=float(source_policy(c).get('openings',{}).get(label,.04))
 assert .02<=c.grips[s]<=.04
 tip,tR=c.pose(label)
 axis=tR[:,1];axis[2]=0;axis/=np.linalg.norm(axis);z=np.array([0.,0.,-1.]);y=np.cross(z,axis);R=np.column_stack([axis,y,z])
 crowded_pickup=c.source_case=='clean/episode_014' and label=='tube0'
 if not hasattr(c,'pickup_rack_clearance'):
  from pickup_clearance import PickupRackClearance
  c.pickup_rack_clearance=PickupRackClearance(c)
 current=c.rm.get_joint(c.robots[s])[0];planner=c.rm.planner[c.robots[s].robot_name]
 # Retain the original grip first. Move along the same tube only when no
 # continuous native-mesh collision-free corridor exists at that grip.
 offsets=([.11,.09,.07,.05,.13] if crowded_pickup else [.09,.07,.11,.05,.13])
 offsets=source_policy(c).get('offset_candidates_m',{}).get(label,offsets)
 preferred_offset=source_policy(c).get('offsets',{}).get(label)
 if preferred_offset is not None:offsets=[preferred_offset]+[x for x in offsets if x!=preferred_offset]
 for offset in offsets:
  contact=tip+tR@np.array([0.,offset,0.]);contact[2]+=source_policy(c).get('grasp_height_offsets_m',{}).get(label,.002)
  rolls=([-1.,1.] if (crowded_pickup or (c.source_case=='clean/episode_028' and label=='tube1')) else [1.,-1.])
  preferred_roll=source_policy(c).get('rolls',{}).get(label)
  if preferred_roll is not None:rolls=[preferred_roll,-preferred_roll]
  for roll in rolls:
   tilt=source_policy(c).get('tilts_deg',{}).get(label,0.)
   yaw=source_policy(c).get('yaw_offsets_deg',{}).get(label,0.)
   RR=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@R@np.diag([roll,roll,1.])@Rotation.from_euler('x',tilt,degrees=True).as_matrix();low=contact-RR@np.array([0,0,c.r['tcp_offset_m']]);high=low+np.array([0,0,.11]);liftgoal=low+np.array([0,0,.17])
   solutions=c.closest_ik(s,high,RR,current,all_solutions=True)
   for joints in sorted(solutions,key=lambda q:np.linalg.norm(q-current)):
    down=c.straight_plan(s,high,RR,low,RR,joints)
    if down is None:continue
    if tilt or yaw:
     collision=c.pickup_rack_clearance.collision_table(s,down['position'])
     if collision:
      c.report.setdefault('pickup_gripper_table_rejections',[]).append(dict(tube=label,offset_m=offset,roll=roll,tilt_deg=tilt,**collision));break
    collision=c.pickup_rack_clearance.collision(s,down['position'])
    if collision:
     c.report.setdefault('pickup_rack_rejections',[]).append(dict(tube=label,offset_m=offset,roll=roll,**collision))
     # All IK branches follow the same Cartesian gripper corridor.
     break
    collision=c.pickup_rack_clearance.collision_other_tubes(s,down['position'],label)
    if collision:
     c.report.setdefault('pickup_other_tube_rejections',[]).append(dict(tube=label,offset_m=offset,roll=roll,phase='descend',**collision))
     break
    up=c.straight_plan(s,low,RR,liftgoal,RR,down['position'][-1])
    if up is None:continue
    path=planner.plan_joint(current,joints)
    if path['status']!='Success':continue
    if not c.native_self_valid(s,path):continue
    if (tilt or yaw) and c.pickup_rack_clearance.collision_table(s,path['position']):continue
    collision=c.pickup_rack_clearance.collision(s,path['position'])
    if collision:continue
    collision=c.pickup_rack_clearance.collision_other_tubes(s,path['position'],label)
    if collision:
     c.report.setdefault('pickup_other_tube_rejections',[]).append(dict(tube=label,offset_m=offset,roll=roll,phase='approach',**collision))
     continue
    c.report.setdefault('pickup_choices',[]).append(dict(tube=label,offset_m=offset,roll=roll,approach_finger_opening_m=c.grips[s],tilt_deg=tilt,yaw_offset_deg=yaw))
    return dict(tip=tip,contact=contact,R=RR,path=path,down=down,up=up)
 raise RuntimeError('No native collision-free continuous pickup corridor '+label)

def run(c):
 c.report['assignments']=[];pending={}
 order=source_policy(c).get('order',['tube2','tube1','tube0'] if c.source_case=='clean/episode_040' else ['tube0','tube1','tube2'])
 holes=source_policy(c).get('holes',[4,5,0])
 assert sorted(order)==['tube0','tube1','tube2'] and len(set(holes))==3 and all(0<=h<10 for h in holes)
 c.report['source_repair_policy']=source_policy(c)
 c.report['tube_execution_order']=order
 # Sequential task semantics, one tube at a time. Nearest side grasps each tube.
 for i,hole in enumerate(holes):
  label=order[i];s='left' if c.pose(label)[0][0]<0 else 'right';tip,tR=c.pose(label)
  neighbor_before={other:c.pose(other)[0].copy() for other in order[i+1:]}
  if i in pending:info=pending.pop(i)
  else:
   info=prepare_pickup(c,s,label);c.path(s,info['path'],label+'_approach',duration=.4,speed=2.0)
  tip=info['tip'];contact=info['contact'];R=info['R'];down=info['down'];up=info['up']
  c.linear(s,contact,R,label+'_descend',duration=.55,plan_override=down)
  c.grips[s]=0.;c.tick(label+'_grasp',9)
  c.linear(s,contact+np.array([0,0,.17]),R,label+'_lift',duration=.65,plan_override=up)
  lifted=c.pose(label)[0];lift=float(lifted[2]-tip[2]);c.report.setdefault('lift_m',{})[label]=lift
  if lift<.06:raise RuntimeError('Physical grasp did not lift '+label+': '+str(lift))
  for other,previous_tip in neighbor_before.items():
   if c.pose(other)[0][2]-previous_tip[2]>.04:raise RuntimeError('Non-target tube co-lifted '+other+' while lifting '+label)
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
   if i==1 and np.linalg.norm(finalp[:2]-c.pose(order[0])[0][:2])<.11:continue
   if path['status']=='Success':
    seed=np.asarray(path['position'][-1]);startp=handp.copy();valid=True;extra=0.
    targets=[np.array([*c.holes[hole][:2],max(actual[2],.98) if i==2 else actual[2]])]
    if i!=2:targets += [c.holes[hole]+np.array([0,0,.025]),c.holes[hole]-np.array([0,0,.055])]
    for target_tip in targets:
     endp=target_tip-handR@relp;segment=c.straight_plan(s,startp,handR,endp,handR,seed)
     if segment is None:valid=False;break
     neighbor_collision=c.pickup_rack_clearance.collision_other_tubes(s,segment['position'],label)
     if neighbor_collision:
      c.report.setdefault('insertion_neighbor_rejections',[]).append({'tube':label,'spin_deg':spin,'collision':neighbor_collision});valid=False;break
     pts=np.vstack([seed,segment['position']]);extra+=float(np.max(np.abs(np.diff(pts,axis=0)),axis=1).sum());seed=pts[-1];startp=endp
    if valid:
     qpath=np.vstack([c.rm.get_joint(c.robots[s])[0],path['position']]);cost=float(np.max(np.abs(np.diff(qpath,axis=0)),axis=1).sum())+extra;choices.append((candidate,path,spin,cost))
  if not choices:raise RuntimeError('No upright and insertion wrist posture '+label)
  upright,path,spin,_=min(choices,key=lambda x:(abs((x[2]-preferred+180)%360-180),x[3]));c.report.setdefault('upright_spin_deg',{})[label]=spin
  c.path(s,path,label+'_upright',duration=.6,speed=1.9)
  high=np.array([*c.holes[hole][:2],max(c.pose(label)[0][2],.98 if i==2 else c.holes[hole][2]+.055)])
  try:c.object_move(s,label,high,upright,label+'_transfer',duration=.5)
  except RuntimeError as exc:
   if not source_policy(c).get('measured_transfer_fallback') or 'No continuous Cartesian path' not in str(exc):raise
   from third_insertion import search_native_branches
   branch=search_native_branches(c,s,label,hole,upright,high,reserve_frames=240+300*(2-i))
   if branch is None:raise
   upright,path,turn,clearance=branch
   c.report.setdefault('measured_transfer_branch_repairs',[]).append({'tube':label,'turn_deg':turn,'clearance_m':clearance})
   c.path(s,path,label+'_measured_transfer_branch',duration=.7,speed=1.9)
   c.object_move(s,label,high,upright,label+'_transfer_precision',duration=.22)
  if i==2:
   # Rotate the wrist above all existing caps, then descend from the open front.
   op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR;safe=[]
   for turn in [-60,-90,-30,30,60,90,120,150,180]:
    candidate=Rotation.from_euler('z',turn,degrees=True).as_matrix()@upright;handR=candidate@relR.T
    high_hand=high-handR@relp;low_hand=c.holes[hole]-np.array([0,0,.055])-handR@relp
    clearance=min(np.linalg.norm(low_hand[:2]-c.pose(other)[0][:2]) for other in order[:2])
    if clearance<.09:continue
    path=c.plan(s,high_hand,handR)
    if path['status']!='Success':continue
    straight=c.straight_plan(s,high_hand,handR,low_hand,handR,np.asarray(path['position'][-1]))
    if straight is not None:
     collision=c.pickup_rack_clearance.collision_other_tubes(s,straight['position'],label)
     if collision:c.report.setdefault('insertion_neighbor_rejections',[]).append({'tube':label,'turn_deg':turn,'collision':collision});continue
     if c.pickup_rack_clearance.collision_other_tubes(s,path['position'],label):continue
     if c.native_table_clearance.minimum(s,path['position'])<.001 or c.pickup_rack_clearance.collision(s,path['position']):continue
     safe.append((candidate,path,turn,clearance))
   if not safe:
    from third_insertion import search_native_branches
    branch=search_native_branches(c,s,label,hole,upright,high)
    if branch is not None:safe.append(branch)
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
  neighbor_collision=c.pickup_rack_clearance.collision_other_tubes(s,safe['position'],label)
  if neighbor_collision:
   c.report['measured_insertion_neighbor_collision']=neighbor_collision
   raise RuntimeError('Measured insertion corridor intersects other tube '+label)
  c.report.setdefault('measured_preinsert_clearances_m',{})[label]=c.native_table_clearance.minimum(s,safe['position'])
  c.insert(s,label,c.holes[hole],upright)
  c.grips[s]=.04;c.tick(label+'_release',9)
  hp,hR=c.hand(s)
  try:c.linear(s,hp-hR[:,2]*.055+np.array([0,0,.025]),hR,label+'_retreat',tcp=False,duration=.3)
  except RuntimeError as e:
   if 'No continuous Cartesian path' not in str(e):raise
   c.linear(s,hp+np.array([0,0,.06]),hR,label+'_retreat_up',tcp=False,duration=.3)
  if i<2:
   next_label=order[i+1];next_side='left' if c.pose(next_label)[0][0]<0 else 'right'
   if next_side==s:c.return_home(s,label+'_home')
   else:
    next_info=prepare_pickup(c,next_side,next_label);home_path=c.home_plan(s,label+'_home')
    c.parallel_paths({s:home_path,next_side:next_info['path']},label+'_home_and_'+next_label+'_approach');pending[i+1]=next_info
  else:c.return_home(s,label+'_home')
  c.report['assignments'].append({'tube':label,'arm':s,'hole':hole,'lift_m':lift});c.save()
 c.tick('final_stability',61)
