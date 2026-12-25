"""Bind a complete successful capture schedule to its verified NAS receipt."""
from pathlib import Path
import hashlib,json
import numpy as np
import pyarrow.parquet as pq
from layout_identity import plan_matches,layout_sha256

FILES=('action.parquet','task_trace.jsonl','joint.parquet','scene_isolation_audit.json','result.json','validation.json','effective_scene.json')

def load(baseline):
 baseline=Path(baseline);receipt=json.loads((baseline/'nas_receipt.json').read_text())
 assert receipt['status']=='verified' and receipt['post_publish_full_sha256'] and receipt['local_cleanup']['completed']
 for name in FILES:
  raw=(baseline/name).read_bytes();expected=receipt['manifest'][name]
  assert len(raw)==expected['size'] and hashlib.sha256(raw).hexdigest()==expected['sha256'],name
 result=json.loads((baseline/'result.json').read_text());validation=json.loads((baseline/'validation.json').read_text());effective=json.loads((baseline/'effective_scene.json').read_text());isolation=json.loads((baseline/'scene_isolation_audit.json').read_text())
 assert result['accepted'] and result.get('error') is None and validation['passed'] and all(validation['checks'].values())
 assert result['delivery_relative']==receipt['split']+'/'+receipt['episode']==isolation['delivery'] and isolation['passed']
 assert result['source_layout_sha256']==effective['original_layout_sha256']
 trace=[json.loads(line) for line in (baseline/'task_trace.jsonl').read_text().splitlines()]
 actions=pq.read_table(baseline/'action.parquet').to_pylist();joints=pq.read_table(baseline/'joint.parquet').to_pylist();n=result['frames']
 assert 60<=n<=2400 and len(trace)==len(actions)==len(joints)==n==validation['frames']
 columns=[f'{side}_joint_target_{i}' for side in ('left','right') for i in range(9)]
 frames=[]
 for index,(frame,action,joint) in enumerate(zip(trace,actions,joints)):
  assert frame['frame_idx']==action['frame_idx']==joint['frame_idx']==index
  assert frame['timestamp']==action['timestamp']==joint['timestamp']
  target=[action[column] for column in columns];assert np.isfinite(target).all()
  assert target[7]==target[8] and target[16]==target[17]
  frames.append({'phase':frame['phase'],'source_frame':index,'target':target})
 assert all(frame['phase']=='final_stable' for frame in trace[-60:])
 for frame in trace[-60:]:
  assert len(frame['pairs'])==3
  assert all(pair['xy_m']<.003 and pair['axis_deg']<15 and pair['depth_m']>=.008 for pair in frame['pairs'])
 for side,home in result['home_joint_positions'].items():
  assert all(abs(joints[-1][f'{side}_arm_joint_states_{i}']-home[i])<.05 for i in range(7))
  assert all(abs(joints[-1][f'{side}_ee_joint_states_{i}']-.04)<.005 for i in range(2))
 return receipt,result,effective,frames

def validate(plan,effective,baseline_override=None):
 assert plan['reference_kind']=='accepted_capture' and plan_matches(plan,effective)
 baseline=Path(baseline_override or plan['baseline']);receipt,result,source,frames=load(baseline)
 assert layout_sha256(source)==layout_sha256(effective)
 assert hashlib.sha256((baseline/'task_trace.jsonl').read_bytes()).hexdigest()==plan['source_trace_sha256']
 assert hashlib.sha256((baseline/'action.parquet').read_bytes()).hexdigest()==plan['source_action_sha256']
 assert plan['nas_manifest_id']==receipt['manifest_id'] and plan['frames']==len(frames)
 assert len(plan['frames_data'])==len(frames)
 for source,planned in zip(frames,plan['frames_data']):
  assert source==planned,'Accepted capture frame, phase or recorded target changed'
 return {'passed':True,'reference_kind':'accepted_capture','reference_delivery':result['delivery_relative'],'nas_manifest_id':receipt['manifest_id'],'frames':len(frames),'duration_s':len(frames)/30,'source_trace_sha256':plan['source_trace_sha256'],'original_timing_preserved':True,'all_recorded_action_targets_identical':True,'source_frame_sequence_identical':True,'effective_layout_matched':True,'independent_acceptance_verified':True,'NAS_reference_files_SHA256_verified':True,'final60_qualified_frames_verified':True}

if __name__=='__main__':
 import sys
 request=json.load(sys.stdin);print(json.dumps(validate(request['plan'],request['effective'])))
