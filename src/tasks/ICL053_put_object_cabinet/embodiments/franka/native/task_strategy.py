"""ICL053 strategy authored for frozen X5 layout and public Franka geometry.
Only robot joint targets change during execution. Drawer and object move by contact.
"""
import numpy as np
from scipy.spatial.transform import Rotation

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
 origin,rot=frame(c);inward=rot[:,0];outward=-inward
 # Horizontal approach; pinch the horizontal handle above/below, then pull.
 y=np.array([0.,0.,getattr(c,'handle_roll_sign',1. if c.drawer_arm=='left' else -1.)]);z=inward;x=np.cross(y,z);tool=np.column_stack([x,y,z]);s=getattr(c,'drawer_arm','left')
 h=handle(c);c.grips[s]=.04
 c.move(s,h+outward*.07,tool,'handle_approach')
 c.line(s,h+outward*.001,tool,'handle_engage')
 c.grips[s]=0.;c.tick('pinch_handle',18)
 c.report.setdefault('drawer_initial_m',drawer_opening(c))
 distance=max(.005,.12-drawer_opening(c))
 for d in np.linspace(distance/12,distance,12):
  c.move(s,h+outward*(float(d)+.001),tool,'pull_drawer',duration=.2)
  c.report['drawer_max_open_m']=max(c.report.get('drawer_max_open_m',0.),drawer_opening(c));c.save()
 if drawer_opening(c)<.095:raise RuntimeError('Physical drawer pull failed: '+str(drawer_opening(c)))
 c.grips[s]=.04;c.tick('release_handle',9)
 p,hr=c.hand(s);tcp=p+hr@np.array([0,0,c.r['tcp_offset_m']])
 if getattr(c,'handle_roll_sign',1.)<0:c.line(s,tcp+np.array([0,0,.07]),hr,'clear_handle_up',step=.015)
 else:c.line(s,tcp+outward*.06,tool,'clear_handle')
 c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'park_drawer_arm')

def put_cube(c):
 s=getattr(c,'object_arm','right');p,_=c.pose('target');initial=p.copy();tool=topdown([1 if s=='right' else -1,0,0]);c.grips[s]=.04
 c.move(s,p+[0,0,.09],tool,'cube_approach');c.line(s,p,tool,'cube_descend')
 c.grips[s]=0.;c.tick('cube_close',18)
 c.line(s,p+[0,0,.10],tool,'cube_lift');raised,_=c.pose('target')
 if raised[2]-initial[2]<.05:raise RuntimeError('Physical cube grasp failed')
 hp,hr=c.hand(s);pp,pr=c.pose('target');rel=hr.T@(pp-hp)
 c.report['cube_lift_m']=float(raised[2]-initial[2])
 # Open portion of second drawer, source asset floor/side collision surfaces.
 opening=drawer_opening(c);dest=metric(c,[-.035,-.035,-.197683*.16],opening);dest[2]+=.015+.002
 c.report['placement_target_world']=dest.tolist();c.save()
 handgoal=dest-tool@rel
 c.move(s,handgoal+[0,0,.19],tool,'cube_transfer_high',tcp=False)
 # Re-read the physical grasp offset after acceleration and settling.
 hp,hr=c.hand(s);pp,pr=c.pose('target');rel=hr.T@(pp-hp);handgoal=dest-tool@rel
 c.move(s,handgoal+[0,0,.07],tool,'cube_above_drawer',tcp=False)
 hp,hr=c.hand(s);pp,pr=c.pose('target');rel=hr.T@(pp-hp)
 dest=metric(c,[-.035,-.035,-.197683*.16],drawer_opening(c));dest[2]+=.015+.002;handgoal=dest-tool@rel
 c.report['placement_target_world']=dest.tolist()
 try:c.move(s,handgoal,tool,'cube_place',tcp=False,duration=.6)
 except RuntimeError as exc:
  if not str(exc).startswith('Tracking error') or not release_ready(c):raise
  c.report['contact_limited_placement']={'error':str(exc),'cube_world':c.pose('target')[0].tolist(),'safe_release_volume':True};c.save()
 c.grips[s]=.04;c.tick('cube_release',15)
 c.move(s,handgoal+[0,0,.18],tool,'cube_retreat',tcp=False)
 c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'park_cube_arm')
 c.tick('cube_settle',15)

def release_ready(c):
 origin,rot=frame(c);p,orientation=c.pose('target');half=c.block['raw_half_extent_m']*c.block['scale']
 corners=np.array([[a,b,d] for a in (-half,half) for b in (-half,half) for d in (-half,half)])@orientation.T+p
 local=(corners-origin)@rot+np.array([drawer_opening(c),0,0])
 low=local.min(0);high=local.max(0);floor=-.197683*.16
 return bool(low[0]>-.367573*.22-.002 and high[0]<.362173*.22+.002 and low[1]>-.363721*.22-.002 and high[1]<.366025*.22+.002 and floor-.004<low[2]<floor+.02 and high[2]<.176089*.16+.005)

def close_drawer(c):
 origin,rot=frame(c);inward=rot[:,0];outward=-inward;y=np.array([0.,0.,getattr(c,'handle_roll_sign',1. if c.drawer_arm=='left' else -1.)]);tool=np.column_stack([np.cross(y,inward),y,inward]);s=getattr(c,'drawer_arm','left')
 # Closed fingertips push the actual handle face; no fixture joint commands.
 c.grips[s]=0.;h=handle(c);c.move(s,h+outward*.06,tool,'close_approach')
 for _ in range(32):
  if drawer_opening(c)<.003:break
  hp,hr=c.hand(s);tcp=hp+hr@np.array([0,0,c.r['tcp_offset_m']])
  c.move(s,tcp+inward*.01,tool,'push_closed',duration=.18)
 if drawer_opening(c)>.008:raise RuntimeError('Drawer remained open after physical push')
 c.tick('drawer_settle',15)
 h=handle(c);c.move(s,h+outward*.08,tool,'close_retreat')
 c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'home_final')
 c.grips[s]=.04;c.tick('final_settle',30)

def evaluate(c):
 origin,rot=frame(c);p,_=c.pose('target');o=drawer_opening(c);local=rot.T@(p-origin)+[o,0,0]
 h=c.block['raw_half_extent_m']*c.block['scale']
 checks={'drawer_was_opened':c.report.get('drawer_max_open_m',0)>.095,'cube_was_lifted':c.report.get('cube_lift_m',0)>.05,'drawer_closed':abs(o)<.008,'cube_inside_xy':bool(-.367573*.22+h<local[0]<.362173*.22-h and -.363721*.22+h<local[1]<.366025*.22-h),'cube_on_second_drawer_floor':abs(float(local[2])-(-.197683*.16+h))<.009}
 return {'passed':all(checks.values()),'checks':checks,'drawer_opening_m':o,'cube_world':p.tolist(),'cube_cabinet_local_metric':local.tolist()}

def run_task(c):
 import time
 for name,fn in [('open_drawer',open_drawer),('put_cube',put_cube),('close_drawer',close_drawer)]:
  t=time.monotonic();f=c.frames
  if name=='open_drawer':
   for trial in range(3):
    try:fn(c);break
    except RuntimeError as exc:
     if 'Physical drawer pull failed' not in str(exc) or trial==2:raise
     c.report.setdefault('handle_regrasp',[]).append({'trial':trial,'opening_m':drawer_opening(c)})
     c.grips[c.drawer_arm]=.04;c.tick('release_for_regrasp',9)
     hp,hr=c.hand(c.drawer_arm);tcp=hp+hr@np.array([0,0,c.r['tcp_offset_m']]);c.move(c.drawer_arm,tcp-frame(c)[1][:,0]*.07,hr,'clear_for_regrasp')
  else:fn(c)
  c.report.setdefault('phase_timing',{})[name]={'wall_s':time.monotonic()-t,'frames':c.frames-f};c.save()
 return evaluate(c)
