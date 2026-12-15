import ast,json,numpy as np,torch
from curobo.types import JointState
from scipy.spatial.transform import Rotation
assert not c.capture
history=json.loads((TASK/'reports/qualification/clean/episode001/history.json').read_text());entry=next(e for e in history if e['active']=='cat0_2');rows=[]
for rejection in entry['report']['grasp_preflights'][-1]['rejected']:
 if 'No collision-checked continuous contact plan: ' not in rejection['error']:continue
 detail=ast.literal_eval(rejection['error'].split('No collision-checked continuous contact plan: ',1)[1]);side=rejection['arm'];pp=c.rm.planner[c.robots[side].robot_name]
 while hasattr(pp,'wrapped'):pp=pp.wrapped
 kin=pp.motion_planner.ik_solver.kinematics
 for state_name,q in [('seed',detail['seed']),('goal',detail['diagnostics'].get('goal_joint_pos'))]:
  if q is None:continue
  state=kin.compute_kinematics(JointState.from_position(torch.tensor([q],device='cuda',dtype=torch.float32),joint_names=kin.joint_names));spheres=state.robot_spheres.detach().cpu().numpy().reshape(-1,4);nearest=[]
  for name,box in pp.scene_model['cuboid'].items():
   if name=='cat0_2_body':continue
   pose=np.asarray(box['pose']);rot=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();local=(spheres[:,:3]-pose[:3])@rot;delta=np.abs(local)-np.asarray(box['dims'])/2;distance=np.linalg.norm(np.maximum(delta,0),axis=1)+np.minimum(np.max(delta,axis=1),0)-spheres[:,3];distance[spheres[:,3]<=0]=np.inf;idx=int(np.argmin(distance));nearest.append({'obstacle':name,'signed_distance_m':float(distance[idx]),'sphere_index':idx,'sphere':spheres[idx].tolist()})
  cfgself=kin.config.self_collision_config;pairs=cfgself.collision_pairs.cpu().numpy().astype(int);padding=cfgself.sphere_padding.cpu().numpy();ii,jj=pairs.T;raw=np.linalg.norm(spheres[ii,:3]-spheres[jj,:3],axis=1)-spheres[ii,3]-spheres[jj,3];padded=raw-padding[ii]-padding[jj];selfrows=[]
  for pairidx in np.argsort(padded)[:3]:
   i,j=pairs[pairidx];selfrows.append({'spheres':[int(i),int(j)],'raw_gap_m':float(raw[pairidx]),'padding_m':[float(padding[i]),float(padding[j])],'padded_gap_m':float(padded[pairidx])})
  rows.append({'self_collision':selfrows,'arm':side,'tilt_rad':rejection['tilt_rad'],'jaw_delta':rejection['jaw_delta'],'state':state_name,'nearest':sorted(nearest,key=lambda x:x['signed_distance_m'])[:4]})
(TASK/'reports/contact_collision_distances.json').write_text(json.dumps(rows,indent=2));print('COLLISION_NEAREST',json.dumps(rows),flush=True)
