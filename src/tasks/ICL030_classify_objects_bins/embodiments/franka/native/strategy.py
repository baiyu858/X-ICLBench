"""Measured physical Panda grasp/transfer/release; no object attachments or pose commands."""
import json,time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scene_planning import update

def rotation(yaw):return Rotation.from_euler('z',yaw).as_matrix()@np.diag([1.,-1.,-1.])
def run(c,labels=None,arms=None):
 from contact_kinematics import ContactKinematics
 import yaml
 c.fk=ContactKinematics(yaml.safe_load((c.RUNTIME/'franka_curobo.yml').read_text())['robot_cfg']['kinematics']['urdf_path'])
 c.joint_velocity_limits=np.array([2.,2.,2.,2.,2.5,2.5,2.5]);c.report['completed_objects']=[]
 c.tick('source_initial',6)
 order=[x['label'] for x in c.manifest['objects'] if x['role'] not in ('container','already_sorted') and x['label'].startswith('cat')]
 for label in order:
  if labels is not None and label not in labels:continue
  p,objrot=c.pose(label);p=p+np.asarray(getattr(c,'planning_pose_offsets',{}).get(label,[0,0,0]));objrot=Rotation.from_euler('z',getattr(c,'planning_yaw_offsets',{}).get(label,0)).as_matrix()@objrot;bucket='basket'+label[3];bp,br=c.pose(bucket);model=c.models[label];slots=c.manifest['slots_local_xy'];slot=np.asarray(slots[label]);side=(arms or c.effective.get('action_overrides',{}).get('arms',{})).get(label,'left' if p[0]<0 else 'right');c.active=label
  update(c,side,exclude=[label]);planner=c.rm.planner[c.robots[side].robot_name];offset=np.array([0,0,c.r['tcp_offset_m']]);yaw=Rotation.from_matrix(objrot).as_euler('xyz')[2];rejected=[];choice=None
  # Test each jaw branch through source contact, lift and complete destination descent before execution.
  for delta in getattr(c,'grasp_deltas',[0,np.pi,np.pi/2,-np.pi/2]):
   tool=rotation(yaw+delta);desired=rotation(delta);center=p.copy();center[2]+=.002
   # Keep the object's yaw-aligned local support in its designated source bin slot.
   desired_object=br@Rotation.from_euler('z',-yaw).as_matrix()@objrot
   support=np.asarray(model.get('support_vertices_m')) if model.get('support_vertices_m') is not None else np.array([[x,y,z] for x in [model['low_m'][0],model['high_m'][0]] for y in [model['low_m'][1],model['high_m'][1]] for z in [model['low_m'][2],model['high_m'][2]]])
   local_low=float((support@(br.T@desired_object).T)[:,2].min())
   # Panda's open-finger planner envelope must clear the original rim.
   # Release above it, then let the unmodified source contacts settle the payload.
   dest=bp+br@np.r_[slot,.0385+.006-local_low]
   approach=center+[0,0,.08]-tool@offset;grasp=center-tool@offset;lift=grasp+[0,0,.12]
   try:
    path=planner.plan_path(c.rm.get_joint(c.robots[side])[0],np.r_[approach,Rotation.from_matrix(tool).as_quat()[[3,0,1,2]]].tolist(),c.robots[side].entity_origin_pose)
    if path['status']!='Success':raise RuntimeError('approach planner rejected '+str(path.get('diagnostics')))
    seed=np.asarray(path['position'])[-1];prepared=[];start=approach.copy();rr=tool.copy()
    relative=tool.T@(p-grasp);relative_rotation=tool.T@objrot;endrot=desired_object@relative_rotation.T
    handdest=dest-endrot@relative;high_z=max(lift[2],handdest[2]+.12)
    endgoals=[(grasp,tool),(lift,tool),(np.r_[lift[:2],high_z],tool),(np.r_[handdest[:2],high_z],endrot),(handdest,endrot)]
    for segment_index,(end,er) in enumerate(endgoals):
     n=max(1,int(np.ceil(np.linalg.norm(end-start)/.02)),int(np.ceil(Rotation.from_matrix(rr.T@er).magnitude()/.15)))
     turns=Slerp([0,1],Rotation.from_matrix(np.stack([rr,er])))(np.arange(1,n+1)/n).as_matrix();segment=[]
     for i in range(n):
      goal=start+(end-start)*(i+1)/n
      try:segment_path,seed=c.contact_plan(side,seed,goal,turns[i])
      except RuntimeError as e:raise RuntimeError('segment='+str(segment_index)+' waypoint='+str(i)+' '+str(e))
      segment.extend(segment_path['position'])
     prepared.append({'status':'Success','position':segment});start=end.copy();rr=er.copy()
    choice=(path,prepared,tool,endrot,relative,relative_rotation,dest,handdest);break
   except RuntimeError as e:rejected.append({'jaw_delta':delta,'error':str(e)})
  c.report.setdefault('grasp_preflights',[]).append({'object':label,'arm':side,'rejected':rejected,'passed':choice is not None,'release_policy':'lowest source mesh support6mm above original bin rim; gravity settling, no attachments'});c.save()
  if getattr(c,'preflight_only',False):
   (c.TASK/'reports/route_preflight_probe.json').write_text(json.dumps({'object':label,'arm':side,'rejected':rejected,'passed':choice is not None},indent=2));return
  if choice is None:raise RuntimeError('No complete continuous grasp-transfer branch for '+label+': '+str(rejected))
  path,prepared,tool,endrot,relative,relative_rotation,dest,handdest=choice
  c.grips[side]=.04;c.run_path(side,path,label+'_approach');c.run_path(side,prepared[0],label+'_descend');c.grips[side]=0.;c.tick(label+'_close',18)
  before=c.pose(label)[0].copy();c.run_path(side,prepared[1],label+'_lift');after,actual_rot=c.pose(label);rise=float(after[2]-before[2]);hp,hr=c.hand(side);held_offset=hr.T@(after-hp)
  c.report.setdefault('grasp_checks',[]).append({'object':label,'rise_m':rise,'jaw_m':np.asarray(c.rm.get_end_effector_real_val(c.robots[side])[0]).tolist(),'measured_hand_offset':held_offset.tolist()});c.save()
  if rise<.035:raise RuntimeError('Physical grasp did not lift '+label+': '+str(rise))
  c.held=(label,side,held_offset);c.run_path(side,prepared[2],label+'_raise_clearance');c.run_path(side,prepared[3],label+'_transfer')
  # Recompute destination from the actual held transform, never a presumed grasp center.
  hp,hr=c.hand(side);now,nr=c.pose(label);rel=hr.T@(now-hp);localrot=hr.T@nr;placement_rot=desired_object@localrot.T;goal=dest-placement_rot@rel
  c.line_hand(side,goal,placement_rot,label+'_place',speed=.18)
  c.held=None;c.grips[side]=.04;c.tick(label+'_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.10],hr,label+'_retreat',tcp=False)
  update(c,side);c.run_path(side,planner.plan_joint(c.rm.get_joint(c.robots[side])[0],c.home[side]),label+'_home')
  c.report['completed_objects'].append(label);c.save()
 for side in c.robots:c.grips[side]=.04
 c.tick('final_stability',66)
