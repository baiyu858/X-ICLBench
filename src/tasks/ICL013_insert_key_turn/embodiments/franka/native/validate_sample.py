"""Independent raw-observation, five-video, table and synchronized-schema acceptance."""
import json,sys,math,hashlib,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
T=Path(__file__).resolve().parents[1];sys.path.insert(0,'/autodl-fs/data/ouziyi/workspace/robodojo')
from task_packages.T13_insert_key_turn.tools.expert.mechanism import PadlockState,relative_key_measurement
from task_bimanual import make_bimanual_state
from task_packages.T13_insert_key_turn.tools.expert.geometry import PADLOCK_HOLE_ROTATION
from validate_storage_v2 import validate_storage
from contact_acceptance import validate as validate_contacts

def rot(q):return Rotation.from_quat(np.roll(np.asarray(q),-1)).as_matrix()
def run(directory):
 p=Path(directory);policy_path=p/'acceptance_policy_used.json' if (p/'acceptance_policy_used.json').exists() else T/'configs/acceptance_policy.json';acceptance=json.load(open(policy_path));gates=acceptance['added_numeric_gates'];result=json.load(open(p/'result.json'));assert result['status']=='candidate' and result['robot_task_success'] is True
 assert result['posthoc_speedup_used'] is False and 0<result['video_duration_s']<=80
 contact_proof=validate_contacts(json.load(open(p/'contacts.json')),result['timeline_origin_sim_step'])
 if 'transport_grasp_settling' in result:
  visual=json.load(open(p/'robot_visual_integrity.json'));assert visual['passed'] and len(visual['rows'])==2 and all(row['passed'] and row['changed_pixels']>=500 for row in visual['rows'])
 table=json.load(open(p/'source_table_readback.json'));assert table['passed'] and table['source_episode']==result['source_episode']
 contact=json.load(open(p/'source_contact_readback.json'));assert contact['runtime_material_verified'] and contact['torsion_authored_before_physics'] and sum(len(row['shape_indices']) for row in contact['rows'])==4
 assert all(np.allclose(row['actual'],[[.9,.8,0.]]*2,atol=1e-6) for row in contact['rows'])
 if result['source_episode'].startswith('hard/'):
  hard=json.load(open(p/'hard_source_readback.json'));assert hard['passed'] and hard['source_episode']==result['source_episode']
  original=json.load(open(T/'source/x5'/result['source_episode']/'hard_scene.json'));assert len(hard['distractors'])==len(original['distractors'])
 source=T/'source/x5'/result['source_episode'];assert hashlib.sha256((source/'result.json').read_bytes()).hexdigest()==table['source_result_sha256']
 actual_source_table=json.load(open(source/'runtime_layout.json'))['Table'];assert np.allclose(table['actual_size_m'],actual_source_table['scale'],atol=2e-5);assert np.allclose(table['actual_center_m'],actual_source_table['default_pos'],atol=2e-5)
 trace=[json.loads(l) for l in (p/'task_trace.jsonl').open()];assert len(trace)>500
 steps=np.array([r['step'] for r in trace]);assert np.all(np.diff(steps)==1) and steps[0]==1
 key_bbox=np.asarray(json.load(open(T/'assets/shared/Assets/Object/RoboDojo/Rigid/key/00000/metadata.json'))['geometry']['aligned_bbox']['vertices']);slot_bbox=np.array([[x,y,z] for x in [-.045,.045] for y in [-.031,.031] for z in [0.,.044]])
 trial_lifts={}
 for label in ['key','slot']:
  baseline=[row for row in trace if row['phase']=='grasp_dwell_'+label][-1]
  lifted=[row for row in trace if row['phase'].startswith('trial_lift_'+label)][-1]
  lift=lifted['object_poses'][label][0][2]-baseline['object_poses'][label][0][2];assert lift>=gates.get('trial_lift_min_m',.010),(label,lift)
  trial_lifts[label]=lift
 state=PadlockState();held=make_bimanual_state(acceptance);started=False;completed=False;min_clearance=1e3;max_drift=0.;min_free=1e3
 recipe=json.load(open(p/'motion_recipe_used.json'))
 aligned_confirmation=bool(recipe.get('operation_begin_after_alignment_by_source',{}).get(result['source_episode'],False))
 if aligned_confirmation:assert 'preinsertion_aligned_hold_confirmation' in result
 phases=(('key_insert','insert_dwell','key_turn_clockwise','wait_shackle') if aligned_confirmation else ('key_align','key_insert','insert_dwell','key_turn_clockwise','wait_shackle'));released=set();aligned_raw_depths=[];entry_outside=None;previous_phase=None
 for row in trace:
  for label in ['key','slot']:
   if row['phase']=='release_'+label:released.add(label)
  op=row['phase'].startswith(phases);obs={}
  for label,bbox in [('key',key_bbox),('slot',slot_bbox)]:
   ref=result['grasp_references'][label];side=ref['side'];pos,quat=row['object_poses'][label];r=rot(quat);hp,hq=row['hand_poses'][side];hr=rot(hq);relpos=hr.T@(np.asarray(pos)-hp);relrot=hr.T@r
   registered=row['step']>=ref['step'] or op
   drift=float(np.linalg.norm(relpos-ref['position']));angle=float(np.degrees(Rotation.from_matrix(relrot@np.asarray(ref['rotation']).T).magnitude()));clearance=float((bbox@r.T+pos)[:,2].min()-result['initial_object_low_z'][label])
   o=dict(arm=0 if side=='left' else 1,registered=registered,position_drift_m=drift,angle_drift_deg=angle,clearance_m=clearance,gripper_closed=bool(max(row['fingers'][side])<.039))
   if label=='key':
    free=float(((np.asarray(row['finger_world_corners'])-pos)@r)[:,2].min()-key_bbox[:,2].min());o.update(free_insertion_length_m=free,reserved_segment_clear=free>=.048)
   obs[label]=o
   if completed and label not in released:
    assert drift<=.030 and angle<=45.,('Post-unlock object lost before commanded release',label,row['step'],row['phase'],drift,angle)
   if op:min_clearance=min(min_clearance,clearance);max_drift=max(max_drift,drift)
  if op and not started:
   if aligned_confirmation:
    assert row['phase'].startswith('key_insert') and previous_phase=='both_held_aligned'
    assert len(aligned_raw_depths)>=25 and max(aligned_raw_depths)<=-.020,('Alignment hold confirmation was not outside the hole',aligned_raw_depths)
    bp,bq=row['object_poses']['slot'];kp,kq=row['object_poses']['key'];raw=relative_key_measurement(kp,kq,bp,bq,key_tip_z=float(key_bbox[:,2].min()))
    assert raw['depth_m']<=-.020,('Insertion invariant started after entry',raw)
    entry_outside=-raw['depth_m']
   held.begin_operation(row['step']*.004);started=True
  if started and not op and not completed:
   assert state.opened;held.end_operation(row['step']*.004);completed=True
  ready=held.update(.004,obs,time_s=row['step']*.004)
  if op:
   assert ready and not held.violated;min_free=min(min_free,obs['key']['free_insertion_length_m'])
  bp,bq=row['object_poses']['slot'];kp,kq=row['object_poses']['key'];_,cq=row['object_poses']['lock_core'];sp,_=row['object_poses']['shackle'];br=rot(bq);cr=PADLOCK_HOLE_ROTATION.T@br.T@rot(cq)@PADLOCK_HOLE_ROTATION;ca=math.atan2(cr[1,0],cr[0,0]);opening=float((br.T@(np.asarray(sp)-bp))[1]);m=relative_key_measurement(kp,kq,bp,bq,key_tip_z=float(key_bbox[:,2].min()))
  if aligned_confirmation and row['phase']=='both_held_aligned':aligned_raw_depths.append(m['depth_m'])
  if not ready or not held.started:m['depth_m']=0.
  state.update(dt=.004,**m,core_angle_rad=ca,shackle_open_m=opening)
  previous_phase=row['phase']
 assert state.opened and completed and all(held.report()['success_checks'].values())
 final=trace[-500:];assert all(r['phase']=='final_stable' for r in final)
 for label in ['key','slot']:
  points=np.array([r['object_poses'][label][0] for r in final]);assert np.max(np.linalg.norm(points-points[-1],axis=1))<gates['final_position_stability_m']
  rotations=np.stack([rot(r['object_poses'][label][1]) for r in final]);angles=Rotation.from_matrix(rotations@rotations[-1].T).magnitude();assert np.max(angles)<np.deg2rad(gates['final_rotation_stability_deg'])
  bbox=key_bbox if label=='key' else slot_bbox
  support_low=float((bbox@rotations[-1].T+points[-1])[:,2].min());table_top=float(table['actual_center_m'][2]+table['actual_size_m'][2]/2);allowed_supports=[table_top,result['initial_object_low_z'][label]];assert min(abs(support_low-z) for z in allowed_supports)<gates['final_support_height_tolerance_m']
 assert max(result['home_errors_rad'].values())<gates['home_joint_error_rad']
 import yaml
 hardware=yaml.safe_load((p/'franka_config_used.yml').read_text())
 for side in ['left','right']:
  desired=np.asarray(hardware['robot']['arms'][side]['initial_joint_pos']);q=np.asarray([r['joints'][side] for r in final]);assert np.max(np.abs(q-desired))<gates['home_joint_error_rad']
  assert all(min(r['fingers'][side])>gates['released_finger_min_m'] for r in final)
 storage=validate_storage(p)
 videos=[]
 for n in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  command=['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_read_frames,duration','-of','json',str(p/n)];d=json.loads(subprocess.check_output(command,text=True))['streams'][0]
  assert d['width']==640 and d['height']==480 and d['r_frame_rate']=='30/1' and int(d['nb_read_frames'])==result['frames'] and float(d['duration'])<=80
  subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(p/n),'-f','null','-'],check=True,capture_output=True);videos.append(dict(file=n,**d))
 proof=dict(passed=True,acceptance_policy=acceptance,source=result['source_episode'],mechanism=state.report(),bimanual=held.report(),minimum_operating_clearance_m=min_clearance,maximum_grasp_position_drift_m=max_drift,minimum_key_free_length_m=min_free,physics_rows=len(trace),measured_trial_lifts_m=trial_lifts,validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),storage=storage,videos=videos,table=table,visual_review='pending first-sample human acceptance')
 proof['actual_contact_acceptance']=contact_proof
 if aligned_confirmation:proof['independent_aligned_hold_confirmation']=dict(raw_physics_rows=len(aligned_raw_depths),minimum_key_tip_outside_hole_m=-max(aligned_raw_depths),key_tip_outside_at_first_insertion_m=entry_outside,continuous_original_held_gates_during_insertion_and_turn=True)
 (p/'validation.json').write_text(json.dumps(proof,indent=2));return proof
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
