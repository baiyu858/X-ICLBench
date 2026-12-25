"""Source-X5 socket-first strategy, executed physically with Panda fingers."""
import json,numpy as np
from scipy.spatial.transform import Rotation
from contact_kinematics import ContactKinematics
import yaml

def relocate(c):
 sp,sr=c.pose('socket');charger,_=c.pose('charger');target=sp.copy();target[:2]=[-.08 if charger[0]<0 else .08,-.15]
 if np.linalg.norm(target[:2]-charger[:2])<.12:target[1]=.015
 target_trials=[]
 if hasattr(c,'hard_guard'):
  from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import world_bounds,mesh_intersection
  mesh=c.hard_guard.meshes[c.rigid['socket'].prim_path];chosen=None
  candidates=[target[:2].copy()]+[np.array([x,y]) for y in [-.15,-.05,.05] for x in [-.08,.08,-.18,.18]]
  exhausted=[];contact_blocked={}
  for result_path in (c.TASK/'attempts').glob('batch_'+c.source_case.replace('/','_')+'_*/result.json'):
   try:prior=json.loads(result_path.read_text())
   except (OSError,ValueError):continue
   transfer=prior.get('socket_transfer') or {}
   same_contact=np.allclose(prior.get('grasp_local_m_used',c.report.get('source_grasp_local_m',c.geometry['grasp_local_m'])),c.geometry['grasp_local_m'],atol=1e-6)
   no_route='No feasible physical socket transfer route' in str(prior.get('error','')) or (same_contact and 'No collision-aware nominal grasp/transfer route' in str(prior.get('error','')))
   if prior.get('status')=='failed' and no_route and transfer.get('target_position_m'):
    exhausted.append({'target_position_m':transfer['target_position_m'],'attempt':str(result_path.parent),'reason':'socket transfer route exhausted before execution' if 'No feasible physical socket transfer route' in str(prior.get('error','')) else 'charger routes exhausted after physical socket placement'})
   error=str(prior.get('error',''))
   rejects=(prior.get('hard_motion_clearance') or {}).get('nominal_route_rejections',[])
   if same_contact and prior.get('status')=='failed' and transfer.get('final_position_m') and 'Measured-grasp contact path intersects' in error and rejects and '/Table/' in rejects[-1].get('clutter',''):
    xy=tuple(round(float(v),3) for v in transfer['target_position_m'][:2])
    contact_blocked.setdefault(xy,[]).append({'target_position_m':transfer['target_position_m'],'attempt':str(result_path.parent)})
  for rows in contact_blocked.values():
   if len(rows)>=2:exhausted.append({'target_position_m':rows[0]['target_position_m'],'attempts':[row['attempt'] for row in rows],'reason':'two completed socket placements followed by table-blocked insertion/alignment paths'})
  c.report['previous_socket_destinations_excluded']=exhausted
  seen=[]
  for xy in candidates:
   if any(np.linalg.norm(xy-old_xy)<.001 for old_xy in seen):continue
   seen.append(xy.copy())
   if any(np.linalg.norm(xy-np.asarray(row['target_position_m'])[:2])<.01 for row in exhausted):
    target_trials.append({'position_m':np.r_[xy,target[2]].tolist(),'excluded_reason':'prior socket transfer or subsequent charger route search exhausted for this destination'});continue
   if np.linalg.norm(xy-charger[:2])<.12:continue
   proposal=target.copy();proposal[:2]=xy;mat=np.eye(4);mat[:3,:3]=sr.T;mat[3,:3]=proposal;bounds=world_bounds(mesh,mat);blocked=[]
   for path,other,om,bb in c.hard_guard.obstacles:
    if np.any(bounds[0]>bb[1]) or np.any(bb[0]>bounds[1]):continue
    if mesh_intersection(mesh,mat,other,om):blocked.append(path)
   target_trials.append({'position_m':proposal.tolist(),'blocked_by':blocked})
   if not blocked:chosen=proposal;break
  c.report['hard_socket_target_trials']=target_trials;c.save()
  if chosen is None:raise RuntimeError('No clutter-clear physical socket relocation destination')
  target=chosen
 grasp=np.array([.010,0.,.0125]);tcp=float(c.r['tcp_offset_m']);diagnostics=[];selection=None
 if not hasattr(c,'kinematics'):
  cfg=yaml.safe_load((c.RUNTIME/'franka_curobo.yml').read_text());c.kinematics=ContactKinematics(cfg['robot_cfg']['kinematics']['urdf_path'])
 preferred='left' if sp[0]<0 else 'right'
 for side in [preferred,'right' if preferred=='left' else 'left']:
  planner=c.rm.planner[c.robots[side].robot_name]
  for flip in [0.,np.pi]:
   tool=sr@Rotation.from_euler('x',np.pi).as_matrix()@Rotation.from_euler('z',flip).as_matrix();hp=sp+sr@grasp-tool@[0,0,tcp]
   offset=sp-hp;points=[hp+[0,0,.10],hp,hp+[0,0,.10],target+[0,0,.10]-offset,target+[0,0,.002]-offset]
   seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);passed=True
   for position in points:
    q=Rotation.from_matrix(tool).as_quat()[[3,0,1,2]];path=planner.plan_path(seed,np.r_[position,q].tolist(),c.robots[side].entity_origin_pose)
    if path['status']!='Success':passed=False;break
    if hasattr(c,'hard_guard') and not c.hard_guard.path_clear(side,path['position']):passed=False;break
    seed=np.asarray(path['position'])[-1]
   diagnostics.append({'arm':side,'jaw_flip_rad':float(flip),'passed':passed})
   if passed:selection=(side,tool,hp);break
  if selection:break
 c.report['socket_transfer']={'strategy':'source X5 physical socket-first; no pose commands or attachments','source_grasp_local_m':grasp.tolist(),'source_closed_command_m':.0165,'initial_position_m':sp.tolist(),'target_position_m':target.tolist(),'preflight':diagnostics};c.save()
 if not selection:raise RuntimeError('No feasible physical socket transfer route')
 side,tool,hp=selection;c.grips[side]=.04;c.move(side,hp+[0,0,.10],tool,'socket_approach')
 c.line_hand(side,hp,tool,'socket_descend',speed=.7);c.grips[side]=.0165;c.tick('socket_physical_pinch',18)
 def carry(position,phase,linear=False):
  hand,handr=c.hand(side);obj,objr=c.pose('socket');relative_p=handr.T@(obj-hand);relative_r=handr.T@objr
  handrot=sr@relative_r.T;handpos=np.asarray(position)-handrot@relative_p
  if linear:c.line_hand(side,handpos,handrot,phase,speed=.8)
  else:c.move(side,handpos,handrot,phase)
 carry(sp+[0,0,.10],'socket_lift',True);c.tick('socket_lift_verify',6)
 lift=float(c.pose('socket')[0][2]-sp[2]);c.report['socket_transfer']['measured_lift_m']=lift;c.save()
 if lift<.04:raise RuntimeError('Socket physical grasp/lift failed')
 carry(target+[0,0,.10],'socket_transfer');carry(target+[0,0,.002],'socket_place',True)
 c.grips[side]=.04;c.tick('socket_release',12);hand,handr=c.hand(side);c.line_hand(side,hand+[0,0,.08],handr,'socket_withdraw',speed=.9)
 planner=c.rm.planner[c.robots[side].robot_name];path=planner.plan_joint(np.asarray(c.rm.get_joint(c.robots[side])[0]),c.home[side])
 if hasattr(c,'hard_guard') and path['status']=='Success' and not c.hard_guard.path_clear(side,path['position']):raise RuntimeError('Socket relocation arm home path intersects source clutter or table')
 c.run_path(side,path,'socket_arm_home',speed=1.8);c.tick('socket_post_place_settle',9)
 pos,rot=c.pose('socket');error=float(np.linalg.norm(pos-target));tilt=float(np.degrees(np.arccos(np.clip(rot[:,2]@[0,0,1],-1,1))))
 c.report['socket_transfer'].update(final_position_m=pos.tolist(),position_error_m=error,tilt_deg=tilt,frames_after_transfer=c.frames);c.save()
 if error>.03 or tilt>10:raise RuntimeError('Physically moved socket failed upright placement check')
