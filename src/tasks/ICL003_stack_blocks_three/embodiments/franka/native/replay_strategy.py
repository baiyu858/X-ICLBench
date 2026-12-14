"""Fresh physics replay of source-bound motor targets; no observation/media reuse."""
import hashlib,json
from pathlib import Path
import numpy as np

def candidate_path(c):
 return Path(__file__).resolve().parents[1]/'inputs/franka'/c.row['split']/c.row['delivery_episode']/'physical_replay_candidate.json'

def run(c):
 p=candidate_path(c);d=json.loads(p.read_text());assert d['source_episode']==c.row['source_episode']
 assert d['source_files_sha256']==c.row['source_files_sha256']
 assert d['franka_config_sha256']==c.plan['franka_config_sha256']
 assert d['duration_limit_s']==c.row['duration_limit_s'] and d['physics_dt_s']==.004 and d['fps']==30
 assert d['expected_frames_including_final_settle']<=int(c.row['duration_limit_s']*30+1e-6)
 (c.out/'controller_replay_candidate.json').write_bytes(p.read_bytes())
 c.report.update(controller_mode='fresh_source_bound_motor_replay_free_motion_only_retimed',replay_candidate_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),replay_reference=d['reference'],stack_steps=[],lift_evidence={})
 initial={label:c.pose(label)[0].copy() for label in c.rigid};c.report['initial_positions']={k:v.tolist() for k,v in initial.items()}
 before={};lifted={};released={}
 for group in d['groups']:
  phase=group['phase'];c.report['current_phase']=phase;c.save()
  if phase in ['lift_block_1','lift_block_2']:
   label=phase[len('lift_'):];before[label]=c.pose(label)[0].copy()
  for sample in group['targets']:
   for i,side in enumerate(c.arm_sides):
    values=np.asarray(sample[i*9:(i+1)*9],dtype=float);assert values.shape==(9,) and np.isfinite(values).all()
    assert abs(values[7]-values[8])<1e-7
    c.targets[side]=values[:7];c.grips[side]=float(values[7])
   c.tick(phase)
  for label in ['block_1','block_2']:
   if phase=='lift_'+label+'_track':
    lifted[label]=float(c.pose(label)[0][2]-before[label][2]);c.report['lift_evidence'][label]=lifted[label]
    assert lifted[label]>.035,(label,'fresh physical lift failed',lifted[label]);c.save()
   if phase=='retreat_'+label+'_track':
    support='block_0' if label=='block_1' else 'block_1';actual=c.pose(label)[0];base=c.pose(support)[0];xy=float(np.linalg.norm(actual[:2]-base[:2]));assert xy<.015,(label,'fresh release shifted',xy)
    side=d['reference']['stack_arms'][label]
    assert np.isclose(c.grips[side],c.r['gripper_open_m'],atol=1e-7)
    c.report['stack_steps'].append(dict(block=label,support=support,arm=side,lift_m=lifted[label],final_position=actual.tolist(),xy_error_m=xy,physical_grasp=True,released=True));released[label]=True;c.save()
 assert len(c.report['stack_steps'])==2 and all(released.values())
 return dict(passed=True,physical_grasp_lifts=lifted,order_bottom_to_top=['block_0','block_1','block_2'],candidate_replay='Fresh physics; contact,grasp,lift,release and endpoint tracking samples unchanged; only free command trajectories retimed')
