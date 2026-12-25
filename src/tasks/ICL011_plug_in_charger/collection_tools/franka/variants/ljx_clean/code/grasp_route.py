"""Choose arm and symmetric jaw orientation with collision-aware nominal plans."""
import numpy as np
from scipy.spatial.transform import Rotation
from contact_kinematics import ContactKinematics
import yaml,json,zipfile
def choose(c,p0,r0,sp,sr):
 local_tool=np.column_stack([[0,1,0],[1,0,0],[0,0,-1]])
 grasp=p0+r0@np.asarray(c.geometry['grasp_local_m'])
 desired=sr@Rotation.from_euler('x',np.pi/2).as_matrix()
 seated=sp+sr@np.r_[c.pair['center_xy_m'],c.geometry['socket_surface_z_m']]
 if not hasattr(c,'kinematics'):
  cfg=yaml.safe_load((c.RUNTIME/'franka_curobo.yml').read_text());c.kinematics=ContactKinematics(cfg['robot_cfg']['kinematics']['urdf_path'])
 high=max(float(p0[2]+.17),float(seated[2]+.14));diagnostics=[]
 # Do not repeat a route that already failed physical execution on this source.
 blocked={}
 for result in (c.TASK/'attempts').glob('batch_'+c.source_case.replace('/','_')+'_*'+'/result.json'):
  try:previous=json.loads(result.read_text())
  except (OSError,ValueError):continue
  if previous.get('status')!='failed':continue
  if not np.allclose(previous.get('grasp_local_m_used',c.report['source_grasp_local_m']),c.geometry['grasp_local_m'],atol=1e-6):continue
  if bool(previous.get('socket_transfer'))!=bool(c.report.get('socket_transfer')):continue
  error=str(previous.get('error',''))
  # The user allows physical socket movement; retry routes rejected only by
  # the obsolete 3cm control bound under the new 5cm feedback policy.
  if 'Socket moved beyond bounded insertion feedback range' in error:
   try:
    with zipfile.ZipFile(result.parent/'task_code.zip') as archive:
     if 'np.linalg.norm(sp_now-socket_initial)>.03' in archive.read('task_strategy.py').decode():continue
   except (OSError,KeyError,zipfile.BadZipFile,UnicodeDecodeError):pass
  if 'Open-finger measured return path intersects' in error:
   try:
    with zipfile.ZipFile(result.parent/'task_code.zip') as archive:
     if 'alternate_prechecked' not in archive.read('task_strategy.py').decode():continue
   except (OSError,KeyError,zipfile.BadZipFile,UnicodeDecodeError):pass
  numerical_failure=False
  if 'No continuous local contact IK' in error:
   try:
    with zipfile.ZipFile(result.parent/'task_code.zip') as archive:numerical_failure='pe>.0025' in archive.read('contact_kinematics.py').decode()
   except (OSError,KeyError,zipfile.BadZipFile,UnicodeDecodeError):pass
  if not numerical_failure and not any(reason in error for reason in ['Both-blade physical insertion','Contact branch physically blocked','Hard visual clutter intersection','Socket moved beyond','Measured-grasp contact path intersects','Charger lost during transfer','Physical charger grasp/lift failed','Open-finger measured return path','Actual free-space path intersects']):continue
  for candidate in previous.get('nominal_grasp_route_candidates',[]):
   if candidate.get('passed'):
    key=(candidate['arm'],round(candidate['jaw_flip_rad'],3),round(candidate['pin_symmetry_rad'],3),('front' if abs(candidate['rotation_workspace'][0])<.01 and candidate['rotation_workspace'][1]<-.05 else 'central' if abs(candidate['rotation_workspace'][0])<.01 else 'source')+('_raised' if candidate['rotation_workspace'][2]>high+.05 else ''))
    blocked[key]=str(result.parent)
 c.report['previous_physical_routes_excluded']=[{'signature':list(k),'attempt':v} for k,v in blocked.items()]
 variant=getattr(c,'route_variant',0)
 # Cross-table failures consistently used the charger-side arm; prefer the
 # socket-side arm for final insertion, retaining both-arm feasibility search.
 preferred='left' if sp[0]<0 else 'right'
 if c.source_case.startswith('hard/'):
  preferred=min(c.robots,key=lambda side:np.linalg.norm(
      p0[:2]-np.asarray(c.r['arms'][side]['base_pos'][:2])))
 pin_options=[np.pi,0] if variant else [0,np.pi]
 jaw_options=[np.pi,0] if variant else [0,np.pi]
 if c.report.get('socket_transfer'):
  pin_options=[np.pi,0];jaw_options=[np.pi,0]
 for side in [preferred,'right' if preferred=='left' else 'left']:
  planner=c.rm.planner[c.robots[side].robot_name]
  for flip in jaw_options:
   tool=r0@local_tool@Rotation.from_euler('z',flip).as_matrix()
   hand=grasp-tool@[0,0,c.r['tcp_offset_m']]
   gt=tool.T@(p0-hand);gr=tool.T@r0
   for pin_flip in pin_options:
    desired=sr@Rotation.from_euler('x',np.pi/2).as_matrix()@Rotation.from_euler('y',pin_flip).as_matrix()
    endrot=desired@gr.T
    for center in [[p0[0],p0[1],high],[0.,.05,high],[p0[0],p0[1],high+.10],[0.,.05,high+.10],[0.,-.12,high],[0.,-.12,high+.10]]:
     workspace=('front' if abs(center[0])<.01 and center[1]<-.05 else 'central' if abs(center[0])<.01 else 'source')+('_raised' if center[2]>high+.05 else '')
     key=(side,round(float(flip),3),round(float(pin_flip),3),workspace)
     if key in blocked:continue
     seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);points=[(hand+[0,0,.1],tool),(hand,tool),(np.array(center)-tool@gt,tool),(np.array(center)-endrot@gt,endrot),(seated+[0,0,.14]-endrot@gt,endrot),(seated+[0,0,.026]-endrot@gt,endrot)]
     if center[2]>high+.05:points.insert(4,(seated+[0,0,.24]-endrot@gt,endrot))
     passed=True
     for phase,(pos,rot) in enumerate(points):
      q=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
      path=planner.plan_path(seed,np.r_[pos,q].tolist(),c.robots[side].entity_origin_pose)
      if path['status']!='Success':passed=False;break
      if hasattr(c,'hard_guard') and not c.hard_guard.path_clear(side,path['position']):passed=False;break
      seed=np.asarray(path['position'])[-1]
     if passed:
      try:
       # Match the executed short local strokes rather than validating a
       # global joint path that can change redundant branches during insertion.
       hand_start=seated+[0,0,.026]-endrot@gt
       contact_points=[seed.copy()]
       for above in [.0155]+list(np.linspace(.015,0,21)):
        hand_end=seated+[0,0,float(above)]-endrot@gt
        count=max(1,int(np.ceil(np.linalg.norm(hand_end-hand_start)/.004)))
        for u in np.linspace(0,1,count+1)[1:]:
         seed=c.kinematics.solve(seed,hand_start+u*(hand_end-hand_start),endrot,np.asarray(c.robots[side].entity_origin_pose))
         contact_points.append(seed.copy())
        hand_start=hand_end
       if hasattr(c,'hard_guard') and not c.hard_guard.path_clear(side,contact_points):passed=False
      except RuntimeError:passed=False
     diagnostics.append({'arm':side,'jaw_flip_rad':float(flip),'pin_symmetry_rad':float(pin_flip),'rotation_workspace':center,'passed':passed,'last_nominal_phase':phase})
     if passed:
      c.report['nominal_grasp_route_candidates']=diagnostics
      if hasattr(c,'hard_guard'):c.report['hard_motion_clearance']=c.hard_guard.report
      c.save()
      return side,tool,np.array(center),desired
 c.report['nominal_grasp_route_candidates']=diagnostics;c.save()
 if hasattr(c,'hard_guard') and c.report.get('socket_transfer') and not getattr(c,'auxiliary_park_attempted',False):
  from park_helper import clear_other_arm
  blocked_obstacles=[row['clutter'] for row in c.hard_guard.report.get('nominal_route_rejections',[])]
  for active in [preferred,'right' if preferred=='left' else 'left']:
   if clear_other_arm(c,active,'nominal_grasp_route_search',blocked_obstacles):
    c.report['nominal_park_recovery']={'active_arm':active,'strategy':'one prechecked physical unused-arm fold after exhaustive nominal route rejection; rerun unchanged source route search'};c.save()
    return choose(c,p0,r0,sp,sr)
 raise RuntimeError('No collision-aware nominal grasp/transfer route among both arms and symmetric jaw orientations')
