"""All 250Hz actual link poses versus command FK, every proxy sphere center.

Includes actual finger motion and COM/link frame distinction by using recorded
body_link_pose_w. No inference from TCP error alone.
"""
import argparse,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT.parent/'rokae_wuji_stage2/src')]
from rokae_wuji_stage2.kinematics import PalmKinematics,pose_matrix
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();out=a.run
z=np.load(out/'trajectory_250hz.npz');qtarget=z['q_target'];qactual=z['q_actual'];times=z['time_s'];bz=np.load(out/'body_poses_250hz.npz');poses=bz['poses'];names=bz['body_names'];mapping=json.loads((out/'joint_mapping.json').read_text());summary={};curves=[]
for si,side in enumerate(('left','right')):
 cfg=yaml.safe_load((out/f'models/{side}/robot.yml').read_text())['robot_cfg']['kinematics'];rep=json.loads((out/f'models/{side}/model_report.json').read_text());root=ET.parse(rep['source_mjcf']).getroot().find('worldbody/body');nodes=[]
 def visit(body,parent=None):
  nodes.append((body.get('name'),parent,PalmKinematics._local_transform(body),list(body.findall('joint'))))
  for child in body.findall('body'):visit(child,body.get('name'))
 visit(root);bn=list(names[si]);jn=mapping[side]['physics_joint_names'];maxtracking={};maxmodel={};mover=[];model=[];maxbound=0;fixed_error_max=0.
 for start in range(0,len(times),128):
  n=min(128,len(times)-start);refs={};actualfk={};fixedhandfk={}
  for node,parent,t,joints in nodes:
   transforms=[]
   for qi,q in enumerate((qtarget,qactual,qactual)):
    local=np.broadcast_to(t,(n,4,4)).copy()
    for joint in joints:
     axis=np.fromstring(joint.get('axis','0 0 1'),sep=' ');angle=(qtarget if qi==2 and joint.get('name') not in rep['curobo_joint_names'] else q)[start:start+n,si,jn.index(joint.get('name'))];r=Rotation.from_rotvec(angle[:,None]*axis).as_matrix();delta=np.tile(np.eye(4),(n,1,1));delta[:,:3,:3]=r;local=local@delta
    transforms.append(local)
   refs[node]=transforms[0] if parent is None else refs[parent]@transforms[0];actualfk[node]=transforms[1] if parent is None else actualfk[parent]@transforms[1];fixedhandfk[node]=transforms[2] if parent is None else fixedhandfk[parent]@transforms[2]
  err=np.zeros(n);me=np.zeros(n)
  for node,spheres in cfg['collision_spheres'].items():
   local=np.array([s['center'] for s in spheres]);p=poses[start:start+n,si,bn.index(node)];r=Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix();actual=np.einsum('nij,kj->nki',r,local)+p[:,None,:3]
   target=np.einsum('nij,kj->nki',refs[node][:,:3,:3],local)+refs[node][:,None,:3,3]
   expected=np.einsum('nij,kj->nki',actualfk[node][:,:3,:3],local)+actualfk[node][:,None,:3,3]
   held=np.einsum('nij,kj->nki',fixedhandfk[node][:,:3,:3],local)+fixedhandfk[node][:,None,:3,3]
   fixed_error_max=max(fixed_error_max,float(np.linalg.norm(actual-held,axis=-1).max()))
   e=np.linalg.norm(actual-target,axis=-1).max(1);em=np.linalg.norm(actual-expected,axis=-1).max(1)
   maxtracking[node]=max(maxtracking.get(node,0),float(e.max()));maxmodel[node]=max(maxmodel.get(node,0),float(em.max()));err=np.maximum(err,e);me=np.maximum(me,em)
  mover.extend(err.tolist());model.extend(me.tolist())
  curves.extend({'side':side,'time_s':float(times[start+j]),'maximum_sphere_center_tracking_error_m':float(err[j]),'maximum_model_error_m':float(me[j])} for j in range(n))
 summary[side]={'samples':len(times),'sample_hz':250,'fixed_home_hand_proxy_vs_measured_center_max_m':fixed_error_max,'all_link_all_sphere_center_tracking_max_m':max(mover),'actual_q_source_vs_measured_link_max_m':max(model),'worst_tracking_link':max(maxtracking,key=maxtracking.get),'per_link_tracking_max_m':maxtracking,'per_link_model_max_m':maxmodel,'world_margin_budget_passed':max(mover)<.005,'self_relative_bound_2x_m':2*max(mover),'self_pair_specific_budget_needed':2*max(mover)>.003,'base_link2_pair_tracking_bound_m':maxtracking.get('link0_'+side,0)+maxtracking.get('link2_'+side,0)}
 print(side,summary[side]['all_link_all_sphere_center_tracking_max_m'],flush=True)
(out/'all_link_tracking_250hz.json').write_text(json.dumps(summary,indent=2));(out/'all_link_tracking_curves.json').write_text(json.dumps(curves))
