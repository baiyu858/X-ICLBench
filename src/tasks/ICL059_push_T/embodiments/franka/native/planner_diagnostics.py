"""Read-only physical state and model-FK/contact-path diagnostics in owned worker."""
import copy,importlib,json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def run(ctx,request):
 if request.get('mode')=='closed_scene_memory_snapshot':
  import os,sys,subprocess,torch
  main=sys.modules['__main__'];app=getattr(main,'app',None)
  assert ctx is None and getattr(main,'ctx','unknown') is None and app is not None
  torch.cuda.synchronize()
  raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
  own=[int(line.split(',')[1]) for line in raw.splitlines() if line.split(',')[0].strip()==str(os.getpid())]
  record=dict(time=time.time(),pid=os.getpid(),start_ticks=getattr(main,'START'),worker_token=getattr(main,'TOKEN'),resident_app_available=True,active_scene=False,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),process_gpu_mib=max(own) if own else None,cached_planners=len(getattr(app,'_icl059_verified_planner_cache',{})),physical_steps_executed=0,simulation_restarted=False)
  path=Path(__file__).resolve().parents[1]/'reports/closed_scene_memory_snapshot.json';path.write_text(json.dumps(record,indent=2));return record
 if request.get('mode')=='failed_retreat_repro':
  p=Path(__file__).resolve().with_name('failed_retreat_diagnostics.py');namespace={'__file__':str(p),'__name__':'owned_failed_retreat_diagnostics'};exec(compile(p.read_text(),str(p),'exec'),namespace);return namespace['run'](ctx,request)
 import torch
 from curobo.types import JointState
 import icl059_rollout
 importlib.reload(icl059_rollout)
 from push_t_policy import push_proposal
 env,rm,side=ctx['env'],ctx['rm'],ctx['side'];robot=ctx['robots'][side];backend=rm.planner[robot.robot_name];lm=env.scene_manager.layout_manager
 def pose(label):
  name=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=name,env_idx=0);return np.asarray(p),Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
 p,r=pose('t');target,tr=pose('target_t');proposal=push_proposal(p,r,target,tr);offset=ctx['common']['robot']['tcp_offset_m'];base=np.asarray(robot.entity_origin_pose);br=Rotation.from_quat(base[3:][[1,2,3,0]]).as_matrix()
 def fk(q):
  full=backend._build_cspace_joint_values(q);js=JointState.from_position(torch.as_tensor(full,dtype=torch.float32,device=backend.device_cfg.device).reshape(1,-1),joint_names=backend.cspace_joint_names);x=backend.motion_planner.compute_kinematics(js).tool_poses.to_dict()[backend.ee_link];pos=x.position.detach().cpu().numpy().reshape(-1,3)[0];rot=br@Rotation.from_quat(x.quaternion.detach().cpu().numpy().reshape(-1,4)[0][[1,2,3,0]]).as_matrix();hand=br@(pos-np.asarray(backend.frame_bias))+base[:3];return dict(hand_world=hand.tolist(),tcp_world=(hand+rot[:,2]*offset).tolist())
 current=rm.get_joint(robot)[0].copy();result=dict(time=time.time(),source=ctx['plan_row']['source_episode'],active_arm=side,current_fk=fk(current),actual_hand_world=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]).tolist(),routes=[])
 ranked=[proposal]+proposal.get('alternatives',[])
 for c in ranked[:3]:
  direction=np.asarray(c['direction']);d=direction[:2]/np.linalg.norm(direction[:2]);tool=np.column_stack([np.r_[d,0.],np.r_[d[1],-d[0],0.],[0.,0.,-1.]])
  sphere=ctx['planner']['robot_cfg']['kinematics']['collision_spheres'];reach=max(x['radius']+abs(x['center'][0]) for link in ('panda_leftfinger','panda_rightfinger') for x in sphere[link]);contact=np.asarray(c['contact']).copy();contact[2]=p[2]+.002;start=contact-direction*(reach+.008);end=contact+direction*(c['travel']-reach);seed=current.copy();records=[]
  for point,phase in [(start+[0,0,.07],'approach'),(start,'contact'),(end,'push')]:
   hand=np.asarray(point)-tool@np.array([0.,0.,offset]);quat=Rotation.from_matrix(tool).as_quat()[[3,0,1,2]];path=icl059_rollout.plan_contact_segment(backend,seed,list(hand)+list(quat),robot.entity_origin_pose,phase);record=dict(phase=phase,status=path['status'],goal_tcp=np.asarray(point).tolist())
   if path['status']=='Success':
    points=np.asarray(path['position']);record.update(first_fk=fk(points[0]),last_fk=fk(points[-1]))
    if phase=='push':record['quality']=icl059_rollout.push_path_quality(backend,points,robot.entity_origin_pose,start,end,tool,offset)
    seed=points[-1]
   else:record['diagnostics']=path.get('diagnostics')
   records.append(record)
   if path['status']!='Success':break
  result['routes'].append(records)
 out=Path(__file__).resolve().parents[1]/'reports'/('planner_diagnostics_'+request['request_id']+'.json');out.write_text(json.dumps(result,indent=2));return dict(report=str(out),routes=len(result['routes']))
