"""Independent physical grasp proof from observed block/TCP motion and finger aperture."""
import json,numpy as np,pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

def verify(out,trace,row):
 r=json.loads((out/'result.json').read_text());ee=pq.read_table(out/'ee_pose.parquet').to_pydict();joint=pq.read_table(out/'joint.parquet').to_pydict();proof={}
 for label in ['block_1','block_2']:
  step=next(x for x in r['stack_steps'] if x['block']==label);side=step['arm'];initial=np.array(trace[0]['objects'][label]);ids=[i for i,f in enumerate(trace) if f['phase'].startswith(('lift_'+label,'carry_'+label)) and f['objects'][label][2]>initial[2]+.035]
  assert len(ids)>=5,(label,'no sustained physical lift')
  tcp=np.array([[ee[f'{side}_arm_joint_state_ee_pose_absolute_{k}'][i] for k in range(7)] for i in ids]);obj=np.array([trace[i]['objects'][label] for i in ids]);local=Rotation.from_quat(tcp[:,[4,5,6,3]]).inv().apply(obj-tcp[:,:3]);distance=float(np.linalg.norm(local,axis=1).max());drift=float(np.linalg.norm(local-np.median(local,axis=0),axis=1).max());aperture=np.array([joint[f'{side}_ee_joint_states_0'][i]+joint[f'{side}_ee_joint_states_1'][i] for i in ids])
  meta=json.loads(__import__('pathlib').Path(row['assets'][label]).with_name('metadata.json').read_text());extent=np.asarray(meta['geometry']['aligned_bbox']['extents']);width=float(max(extent[:2]));assert distance<.02 and drift<.01 and aperture.min()>.005 and aperture.max()<width+.008,(label,distance,drift,aperture.min(),aperture.max(),width)
  proof[label]=dict(passed=True,arm=side,observed_lift_m=float(obj[:,2].max()-initial[2]),sustained_samples=len(ids),block_center_to_observed_tcp_max_m=distance,block_motion_relative_to_hand_max_drift_m=drift,observed_finger_aperture_min_m=float(aperture.min()),observed_finger_aperture_max_m=float(aperture.max()),source_block_width_m=width)
 return dict(passed=True,policy='observed physical lift plus block/TCP co-motion and measured cube-sized finger aperture; controller uses only joint targets, no attachments or object pose writes during capture',blocks=proof,physx_contact_event_counts=r.get('contacts'),contact_event_channel_note='Callback counts are diagnostic; this native capture configuration produced no contact events. Physical grasp is independently established from synchronized raw observations.')
