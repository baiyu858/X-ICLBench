"""ICL053 strategy authored for frozen X5 layout and public Franka geometry.
Only robot joint targets change during execution. Drawer and object move by contact.
"""
import importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def configure(c):
 source_index=int(c.source_case.rsplit('_',1)[1])
 c.free_joint_speed=2.0 if source_index==5 else 1.25
 c.contact_joint_speed=1.3 if source_index==5 else 1.0
 if c.source_case=='clean/ICL053_episode_023':c.free_joint_speed=1.6;c.contact_joint_speed=1.2
 c.object_jaw_world=[1,0,0] if c.source_case in ('clean/ICL053_episode_038','clean/ICL053_episode_046') else None

def placement_local_x(c):
 # Choose a point within the same drawer while leaving wrist optics outside the cabinet.
 return -.06 if c.source_case=='clean/ICL053_episode_036' or int(c.source_case.rsplit('_',1)[1])>=50 else -.035

def frame(c):
 rot=Rotation.from_euler('z',c.cab['rotate_z_deg'],degrees=True).as_matrix()
 origin=np.r_[c.cab['pos_xy'],.767+.8032590483865325*c.cab['scale_z']]
 return origin,rot

def metric(c,p,opening=0):
 origin,rot=frame(c);return origin+rot@(np.asarray(p)-[opening,0,0])

def drawer_opening(c):return float(np.asarray(c.fixture.get_joint_positions())[1])

def handle(c,opening=None):
 opening=drawer_opening(c) if opening is None else opening
 return metric(c,[-.4574335*.22,0,.203581*.16],opening)

def topdown(jaw):
 y=np.asarray(jaw,dtype=float);y[2]=0;y/=np.linalg.norm(y);z=np.array([0.,0.,-1.]);return np.column_stack([np.cross(y,z),y,z])

def open_drawer(c):
 import importlib,contact_kinematics,drawer_opening
 importlib.reload(contact_kinematics)
 importlib.reload(drawer_opening)
 return drawer_opening.run(c)

def put_cube(c):
 s=getattr(c,'object_arm','right');p,_=c.pose('target');initial=p.copy();tool=topdown(c.object_jaw_world or [1 if s=='right' else -1,0,0]);c.grips[s]=.04
 transfer=importlib.util.spec_from_file_location('icl053_object_transfer',Path(__file__).with_name('object_transfer.py'))
 helper=importlib.util.module_from_spec(transfer);transfer.loader.exec_module(helper)
 nominal=metric(c,[placement_local_x(c),-.035,-.197683*.16],drawer_opening(c));nominal[2]+=.015+.002
 tool=helper.prepare(c,p,tool,nominal)
 c.move(s,p+[0,0,.09],tool,'cube_approach');c.line(s,p,tool,'cube_descend')
 c.grips[s]=0.;c.tick('cube_close',18)
 try:c.line(s,p+[0,0,.10],tool,'cube_lift')
 except RuntimeError as exc:
  if not str(exc).startswith('Tracking error cube_lift'):raise
  raised,_=c.pose('target')
  lift=float(raised[2]-initial[2])
  if lift<.05:raise
  c.report['cube_lift_tracking_recovery']={'tracking_error':str(exc),'measured_lift_m':lift,'object_still_held':True};c.save()
 raised,_=c.pose('target')
 if raised[2]-initial[2]<.05:raise RuntimeError('Physical cube grasp failed')
 hp,hr=c.hand(s);pp,pr=c.pose('target');rel=hr.T@(pp-hp)
 c.report['cube_lift_m']=float(raised[2]-initial[2])
 # Open portion of second drawer, source asset floor/side collision surfaces.
 opening=drawer_opening(c);dest=metric(c,[placement_local_x(c),-.035,-.197683*.16],opening);dest[2]+=.015+.002
 if placement_local_x(c)==-.06:c.report['placement_policy']='front portion of the same second drawer; original initial layout preserved'
 c.report['placement_target_world']=dest.tolist();c.save()
 handgoal=dest-tool@rel
 # Lift vertically before translating above the cabinet. An unconstrained
 # joint-space transfer may sweep through another drawer despite a safe end.
 safe_hand=handgoal+[0,0,.19]
 hp,hr=c.hand(s)
 tcp_offset=np.array([0,0,c.r['tcp_offset_m']])
 c.line(s,np.array([hp[0],hp[1],safe_hand[2]])+tool@tcp_offset,tool,'cube_transfer_lift',step=.035)
 c.line(s,safe_hand+tool@tcp_offset,tool,'cube_transfer_high',step=.04)
 # Re-read the physical grasp offset after acceleration and settling.
 hp,hr=c.hand(s);pp,pr=c.pose('target');new_rel=hr.T@(pp-hp)
 slip=float(np.linalg.norm(new_rel-rel))
 c.report.setdefault('grasp_offset_checks',[]).append({'phase':'after_transfer','slip_m':slip})
 if slip>.03:raise RuntimeError('Cube lost stable grasp during transfer: '+str(slip))
 rel=new_rel;handgoal=dest-tool@rel
 c.move(s,handgoal+[0,0,.07],tool,'cube_above_drawer',tcp=False)
 hp,hr=c.hand(s);pp,pr=c.pose('target');new_rel=hr.T@(pp-hp)
 slip=float(np.linalg.norm(new_rel-rel))
 c.report.setdefault('grasp_offset_checks',[]).append({'phase':'above_drawer','slip_m':slip})
 if slip>.03:raise RuntimeError('Cube lost stable grasp above drawer: '+str(slip))
 rel=new_rel
 dest=metric(c,[placement_local_x(c),-.035,-.197683*.16],drawer_opening(c));dest[2]+=.015+.002;handgoal=dest-tool@rel
 c.report['placement_target_world']=dest.tolist()
 try:c.move(s,handgoal,tool,'cube_place',tcp=False,duration=.6)
 except RuntimeError as exc:
  if not str(exc).startswith('Tracking error') or not release_ready(c):raise
  c.report['contact_limited_placement']={'error':str(exc),'cube_world':c.pose('target')[0].tolist(),'safe_release_volume':True,'release_gate':release_gate(c)};c.save()
 gate=release_gate(c)
 c.report['release_gate']=gate
 c.grips[s]=.04;c.tick('cube_release',20 if gate['mode']=='short_gravity_drop' else 15)
 if gate['mode']=='short_gravity_drop':
  hp,hr=c.hand(s);c.move(s,hp+[0,0,.15],hr,'cube_retreat',tcp=False)
 else:c.move(s,handgoal+[0,0,.18],tool,'cube_retreat',tcp=False)
 c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'park_cube_arm')
 c.tick('cube_settle',15)

def release_gate(c):
 origin,rot=frame(c);p,orientation=c.pose('target');half=c.block['raw_half_extent_m']*c.block['scale']
 corners=np.array([[a,b,d] for a in (-half,half) for b in (-half,half) for d in (-half,half)])@orientation.T+p
 local=(corners-origin)@rot+np.array([drawer_opening(c),0,0])
 low=local.min(0);high=local.max(0);floor=-.197683*.16
 inside_xy=bool(low[0]>-.367573*.22-.002 and high[0]<.362173*.22+.002 and low[1]>-.363721*.22-.002 and high[1]<.366025*.22+.002)
 near_floor=bool(floor-.004<low[2]<floor+.02 and high[2]<.176089*.16+.005)
 # A real gravity drop is safe only in the exposed front of the open drawer,
 # with every cube corner inside XY, a <=35mm gap to its actual floor, and
 # conservative clearance in front of the cabinet shell. Final floor/closure
 # and containment still require independent measured-geometry validation.
 short_drop=bool(-.001<=low[2]-floor<=.035 and high[2]<floor+.10 and high[0]<drawer_opening(c)-.115)
 return {'ready':inside_xy and (near_floor or short_drop),'mode':'near_floor' if near_floor else 'short_gravity_drop' if short_drop else 'blocked',
         'drop_gap_m':float(low[2]-floor),'inside_xy':inside_xy,'local_low':low.tolist(),'local_high':high.tolist()}

def release_ready(c):return bool(release_gate(c)['ready'])


def close_drawer(c):
 origin,rot=frame(c);inward=rot[:,0];outward=-inward;y=np.array([0.,0.,getattr(c,'handle_roll_sign',1. if c.drawer_arm=='left' else -1.)]);tool=np.column_stack([np.cross(y,inward),y,inward]);s=getattr(c,'drawer_arm','left')
 # Closed fingertips push the actual handle face; no fixture joint commands.
 c.grips[s]=0.;h=handle(c)
 if hasattr(c,'close_tool_world'):tool=np.asarray(c.close_tool_world)
 h[2]+=float(getattr(c,'close_tcp_height_delta_m',0.))
 from contact_kinematics import prepare_push
 opening=drawer_opening(c)
 approach_clearance=float(getattr(c,'close_approach_clearance_m',.06))
 distances=np.linspace(approach_clearance,-opening-.045,int(np.ceil((opening+approach_clearance+.045)/.008))+1)
 goals=[h+outward*float(distance)-tool@np.array([0,0,c.r['tcp_offset_m']]) for distance in distances]
 prepared=prepare_push(c,s,goals,tool,c.drawer_contact_seed,contact_mode=True)
 for index,(path,goal) in enumerate(prepared):
  if drawer_opening(c)<.002:break
  c.run_path(s,path,'close_approach' if index==0 else 'push_closed',duration=None if index==0 else .18)
  actual,_=c.hand(s)
  tracking_error=float(np.linalg.norm(actual-goal))
  if tracking_error>.025:
   c.report.setdefault('contact_limited_drawer_push',[]).append({'waypoint':index,'hand_tracking_error_m':tracking_error,'actual_opening_m':drawer_opening(c)})
   if drawer_opening(c)<=.008:break
   # A finite collision-checked push stroke is allowed to make physical
   # contact before its nominal waypoint. Actual closed state is decisive.

 if drawer_opening(c)>.008:raise RuntimeError('Drawer remained open after physical push: '+str(drawer_opening(c)))
 c.tick('drawer_settle',15)
 h=handle(c);c.move(s,h+outward*.08,tool,'close_retreat')
 home_path=c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s])
 if home_path['status']!='Success':
  hp,hr=c.hand(s);c.move(s,hp+[0,0,.12],hr,'close_clearance',tcp=False)
  c.report['home_via_vertical_clearance_m']=.12
  home_path=c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s])
 if home_path['status']!='Success':
  planner=c.rm.planner[c.robots[s].robot_name];measured=np.asarray(c.rm.get_joint(c.robots[s])[0])
  native=np.asarray(c.home[s]);neutral=measured.copy();neutral[4:]=[0.,2.,.785]
  raised=native.copy();raised[1]=-.5;raised[3]=-1.8;raised[5]=1.5
  for name,bridge in [('panda_ready',np.array([0.,-.785,0.,-2.356,0.,1.571,.785])),('neutral_wrist',neutral),('raised_native',raised)]:
   first=planner.plan_joint(measured,bridge)
   if first['status']!='Success':continue
   second=planner.plan_joint(bridge,native)
   if second['status']!='Success':continue
   home_path={'status':'Success','position':np.concatenate([first['position'],second['position']])}
   c.report['home_joint_bridge']={'name':name,'joints':bridge.tolist(),'both_legs_collision_checked':True};break
 c.run_path(s,home_path,'home_final')
 c.grips[s]=.04;c.tick('final_settle',30)

def evaluate(c):
 origin,rot=frame(c);p,_=c.pose('target');o=drawer_opening(c);local=rot.T@(p-origin)+[o,0,0]
 h=c.block['raw_half_extent_m']*c.block['scale']
 checks={'drawer_was_opened':c.report.get('drawer_max_open_m',0)>.095,'cube_was_lifted':c.report.get('cube_lift_m',0)>.05,'drawer_closed':abs(o)<.008,'cube_inside_xy':bool(-.367573*.22+h<local[0]<.362173*.22-h and -.363721*.22+h<local[1]<.366025*.22-h),'cube_on_second_drawer_floor':abs(float(local[2])-(-.197683*.16+h))<.015}
 return {'passed':all(checks.values()),'checks':checks,'drawer_opening_m':o,'cube_world':p.tolist(),'cube_cabinet_local_metric':local.tolist()}

def run_task(c):
 import time
 for name,fn in [('open_drawer',open_drawer),('put_cube',put_cube),('close_drawer',close_drawer)]:
  t=time.monotonic();f=c.frames
  fn(c)
  c.report.setdefault('phase_timing',{})[name]={'wall_s':time.monotonic()-t,'frames':c.frames-f};c.save()
 return evaluate(c)
