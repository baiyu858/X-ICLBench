import json,time,numpy as np
from scipy.spatial.transform import Rotation
assert c.source_case=='clean/episode_037' and not c.capture and c.pose('tube2')[0][2]>.95
started=time.monotonic();error=None
c.report['third_orientation_search']=[]
i=2;s='left';label='tube2';hole=0;lift=c.report['lift_m']['tube2'];high=np.array([*c.holes[0][:2],.98])
tip,oR=c.pose('tube2');axis=oR[:,1];cross=np.cross(axis,[0,0,1]);angle=np.arccos(np.clip(axis[2],-1,1));upright=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*angle).as_matrix()@oR
try:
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
    detail=dict(hole_id=hole,turn_deg=turn,cap_clearance_m=float(clearance),fallback=turn_group is fallback_turns)
    if clearance<.08:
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
except Exception as exc:
 error=repr(exc)
 if getattr(c,'poisoned',None):raise
report={'source':'clean/episode_037','probe':'same held physical tube; original hole0; cap heuristic .09 to .08m, native mesh safety retained','error':error,'frames':c.frames,'simulation_duration_s':c.frames/30,'wall_s':time.monotonic()-started,'report':c.report,'tubes':{k:c.state(k) for k in c.rigid}}
(TASK/'reports/layout037_clearance08_probe.json').write_text(json.dumps(report,indent=2));print('CLEARANCE08_PROBE_DONE',json.dumps(report),flush=True)
