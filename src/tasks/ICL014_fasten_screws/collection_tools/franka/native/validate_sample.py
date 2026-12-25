import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from layout_identity import adjustments_valid
import pyarrow.parquet as pq
B=Path(__file__).resolve().parents[1]
sys.path[:0]=['/autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/code','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code','/autodl-fs/data/kangning']
def validate(out):
 out=Path(out);r=json.loads((out/'result.json').read_text());effective=json.loads((out/'effective_scene.json').read_text());trace=[json.loads(x) for x in (out/'task_trace.jsonl').read_text().splitlines()];n=r['frames'];checks={'controller_finished_without_error':r['error'] is None,'complete_trace':len(trace)==n,'duration_within_workflow':n<=2400 or (r.get('slow_transition_per_source_workflow',False) and n<=3600),'final_2s_stable_phase':len(trace)>=60 and all(f['phase']=='final_stable' for f in trace[-60:]),'source_layout_hash':hashlib.sha256(Path(effective['original_layout']).read_bytes()).hexdigest()==effective['original_layout_sha256'],'franka_input_hash':hashlib.sha256((out/'franka_config_input.yml').read_bytes()).hexdigest()==effective['franka_config_sha256']}
 checks['authorized_source_pose_adjustments_valid']=adjustments_valid(effective)
 isolation=json.loads((out/'scene_isolation_audit.json').read_text()) if (out/'scene_isolation_audit.json').exists() else None
 if isolation is not None:checks['single_source_scene_isolated']=isolation.get('passed') is True and isolation.get('delivery')==effective['delivery_relative'] and len(isolation.get('actual_bolt_paths',[]))==3 and isolation.get('inactive_nuts_offscreen') is True
 import yaml
 table_config=yaml.safe_load((out/'franka_config_input.yml').read_text())['table']
 common_table=dict(effective['effective_layout']['Table'],scale=table_config['size_m'],default_pos=table_config['center_m'])
 checks['common_table_geometry_preserved']=effective['effective_layout']['Table']==common_table
 original_source=json.loads(Path(effective['original_layout']).read_text());checks['common_table_preserved']=effective['effective_layout']['Table']==common_table
 actual=json.loads((out/'actual_scene.json').read_text());checks['actual_table_configuration_source']=actual['table']==common_table
 table=common_table;center=np.asarray(table['default_pos']);half=np.asarray(table['scale'])/2
 checks['measured_table_bounds_match_source']=np.allclose(actual['table_world_bounds'],[center-half,center+half],atol=2e-6)
 import ast
 source_result=json.loads(Path(effective['original_result']).read_text());source_color=source_result['visual_overrides']['color_rgb']
 colors=[ast.literal_eval(x['value']) for x in actual['table_material_attributes'] if x['attribute']=='inputs:diffuseColor' and '/Ego2SimVisualColor/' in x['prim']]
 if effective['delivery_relative'].startswith('hard/'):
  audit=actual.get('hard_audit',{});checks['hard_source_visual_layer_composed']=audit.get('passed') is True and audit.get('authored_attributes_verified',0)>0 and audit.get('source_layer_sha256')==hashlib.sha256(Path(effective['localized_hard_overrides']).read_bytes()).hexdigest();checks['hard_distractor_count']=len(audit.get('distractors',[]))==len(effective['hard_scene']['distractors'])
 else:checks['measured_table_color_matches_source']=len(colors)==1 and np.allclose(colors[0],source_color,atol=1e-7)
 phase_set={f['phase'] for f in trace};checks['all_three_pairs_attempted']=all('nut'+str(i)+'_release' in phase_set for i in range(3))
 metrics=[]
 for i in range(3):
  final=[f['pairs'][i] for f in trace[-60:]];xy=[];axis=[];depth=[]
  for pair in final:
   np_=np.asarray(pair['position']);bp=np.asarray(pair['bolt_position']);rot=np.asarray(pair['rotation']);low=np.asarray(pair['nut_bbox'])[0];top=np.asarray(pair['bolt_bbox'])[1];xy.append(float(np.linalg.norm(np_[:2]-bp[:2])));axis.append(float(np.degrees(np.arccos(np.clip(rot[2,2],-1,1)))));depth.append(float(top[2]-low[2]))
  checks[f'pair{i}_xy_lt_3mm']=max(xy)<.003;checks[f'pair{i}_axis_lt_15deg']=max(axis)<15;checks[f'pair{i}_depth_ge_8mm']=min(depth)>=.008;checks[f'pair{i}_stable_lt_2mm']=max(np.linalg.norm(np.asarray(pair['position'])-final[-1]['position']) for pair in final)<.002
  metrics.append({'pair':i,'max_xy_m':max(xy),'max_axis_deg':max(axis),'min_depth_m':min(depth)})
 from icl061_finalize import finalize
 finalize(out,n)
 from validate_storage_v2 import validate_storage
 storage=validate_storage(out);checks['synchronized_storage_validation']=storage['passed']
 joint=pq.read_table(out/'joint.parquet').to_pylist()[-1]
 checks['both_arms_home_measured']=all(abs(joint[f'{s}_arm_joint_states_{i}']-r['home_joint_positions'][s][i])<.05 for s in ['left','right'] for i in range(7));checks['both_grippers_open_measured']=all(abs(joint[f'{s}_ee_joint_states_{i}']-.04)<.005 for s in ['left','right'] for i in range(2))
 videos={}
 for name in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,codec_name','-of','json',str(out/name)]))['streams'][0];videos[name]=data
  checks[name+'_format_and_frames']=data['width']==640 and data['height']==480 and int(data['nb_read_frames'])==n and data['r_frame_rate']=='30/1' and data['codec_name']=='h264'
  decode=subprocess.run(['ffmpeg','-v','error','-i',str(out/name),'-f','null','-'],capture_output=True);checks[name+'_full_decode']=decode.returncode==0 and not decode.stderr
 from franka_config.t32_json import align_episode,validate_json
 if not (out/'extensions/franka_diagnostics.json').exists():
  # Only align the original internal JSON once.
  m=json.loads((out/'modalities.json').read_text())
  if 'ee_delta_pose6' in m.get('parquet_rows',{}):align_episode(out)
 public=validate_json(out);checks['public_json_validation']=public['passed']
 checks={k:bool(v) for k,v in checks.items()};report={'passed':all(checks.values()),'checks':checks,'pairs':metrics,'frames':n,'duration_s':n/30,'duration_target_s':80,'duration_target_met':n<=2400,'sample_mode':'direct' if n<=2400 else 'slow_transition','videos':videos,'visual_review':'pending','validator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(out/'validation.json').write_text(json.dumps(report,indent=2));r=json.loads((out/'result.json').read_text());r.update(accepted=report['passed'],robot_task_success=report['passed'],status='completed' if report['passed'] else 'validation_failed');(out/'result.json').write_text(json.dumps(r,indent=2));return report
if __name__=='__main__':print(json.dumps(validate(sys.argv[1]),indent=2))
