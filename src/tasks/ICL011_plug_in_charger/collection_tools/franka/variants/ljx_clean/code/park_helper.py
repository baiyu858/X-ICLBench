"""Temporarily fold the unused Panda only for a measured planner obstruction."""
import json,numpy as np

def clear_other_arm(c,active,phase,blocked_obstacles):
 if getattr(c,'auxiliary_park_attempted',False):return False
 other='right' if active=='left' else 'left';asset=c.rm.robot_key[c.rm.robot_list.index(c.robots[other])]
 paths={p for p,source in c.hard_guard.pose_sources.items() if source[0]=='robot' and source[1] is asset}
 if not any(p in paths for p in blocked_obstacles):return False
 c.auxiliary_park_attempted=True
 report={'active_arm':active,'other_arm':other,'blocked_phase':phase,'reason':'actual planned route blocked by unused arm','candidate_checks':[],'object_pose_commands':0}
 c.report['auxiliary_arm_motion']=report;c.save()
 # The common stand is visual-only in native physics. Include its actual mesh
 # in both planning and recorded-physics checks for this extra movement.
 from tasks.ICL011_plug_in_charger.collection_tools.expert.mesh_clearance import visual_mesh,rigid_matrix,world_bounds
 from pxr import UsdGeom
 stand=json.loads((c.RUNTIME/'actual_scene.json').read_text())['stand']['native_prim']
 try:
  mesh=visual_mesh(c.stage,stand)[0];matrix=rigid_matrix(c.stage,stand,UsdGeom.XformCache())
 except ValueError as exc:
  report['unavailable_stand_geometry']=str(exc);c.save();return False
 if not any(p==stand for p,*_ in c.hard_guard.obstacles):c.hard_guard.obstacles.append((stand,mesh,matrix,world_bounds(mesh,matrix)))
 c.hard_guard.report['additional_guard_objects']=[stand]
 c.hard_guard.report['additional_guard_start_step']=c.step
 c.hard_guard.report['additional_guard_start_frame']=c.frames
 planner=c.rm.planner[c.robots[other].robot_name];selected=None
 failed_angles=[]
 for result_path in (c.TASK/'attempts').glob('batch_'+c.source_case.replace('/','_')+'_*/result.json'):
  try:prior=json.loads(result_path.read_text())
  except (OSError,ValueError):continue
  aux=prior.get('auxiliary_arm_motion') or {};rejects=(prior.get('hard_motion_clearance') or {}).get('nominal_route_rejections',[])
  obstacle=rejects[-1].get('clutter','') if rejects else ''
  if prior.get('status')!='failed' or not aux.get('executed') or aux.get('other_arm')!=other or aux.get('active_arm')!=active:continue
  if not any(reason in str(prior.get('error','')) for reason in ['Actual free-space path intersects','Measured-grasp contact path intersects','Hard visual clutter intersection','No collision-aware nominal grasp/transfer route']):continue
  if obstacle not in paths and 'CameraStand' not in obstacle:continue
  failed_angles.append({'angle_rad':abs(float(aux['target_joints_rad'][0])),'obstacle':obstacle,'attempt':str(result_path.parent)})
 report['previous_park_angles_excluded']=failed_angles;c.save()
 inward_sign=-1 if other=='left' else 1
 candidates=[-inward_sign*1.6,-inward_sign*2.2,inward_sign*2.8,inward_sign*2.6,inward_sign*2.2]
 for signed_angle in candidates:
  if any(abs(abs(signed_angle)-row['angle_rad'])<.05 for row in failed_angles):continue
  goal=c.home[other].copy();goal[0]=signed_angle
  path=planner.plan_joint(np.asarray(c.rm.get_joint(c.robots[other])[0]),goal)
  passed=path['status']=='Success' and c.hard_guard.path_clear(other,path['position'])
  report['candidate_checks'].append({'joint1_rad':float(goal[0]),'passed':bool(passed)})
  if passed:selected=(path,goal);break
 if selected is None:c.save();return False
 path,goal=selected;c.grips[other]=.04;c.aux_trace_side=other;c.aux_joint_trace=[np.asarray(c.rm.get_joint(c.robots[other])[0]).copy()]
 c.run_path(other,path,'temporarily_fold_'+other+'_arm',speed=1.2)
 c.aux_trace_side=None;c.aux_return_side=other;c.aux_return_path=np.asarray(c.aux_joint_trace[::-1])
 report.update(executed=True,target_joints_rad=goal.tolist(),measured_joints_rad=np.asarray(c.rm.get_joint(c.robots[other])[0]).tolist(),park_end_frame=c.frames-1,return_waypoints=len(c.aux_return_path));c.save()
 return True
