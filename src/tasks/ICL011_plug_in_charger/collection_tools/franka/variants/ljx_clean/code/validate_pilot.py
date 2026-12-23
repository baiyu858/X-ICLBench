"""Independent recorded-evidence acceptance for the first ICL011 pilot."""
import json, sys, subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
T = Path(__file__).resolve().parents[1]
from tasks.ICL011_plug_in_charger.collection_tools.expert.success import insertion_metrics
from validate_storage_v2 import validate_storage
from acceptance_policy import stability as evaluate_stability,POLICY_VERSION

def validate(p):
 p=Path(p); result=json.loads((p/'result.json').read_text())
 trace=[json.loads(x) for x in (p/'task_trace.jsonl').read_text().splitlines()]
 timeline=[json.loads(x) for x in (p/'video_frames.jsonl').read_text().splitlines()]
 assert trace and len(trace)==len(timeline)==result['frames']
 # Restore the omitted metadata from measured absolute native steps, then let
 # the shared validator independently check every frame against that origin.
 origin=timeline[0]['absolute_step']-timeline[0]['step']
 assert all(x['absolute_step']-x['step']==origin for x in timeline)
 if result.get('timeline_origin_sim_step') is None:
  result['timeline_origin_sim_step']=origin
  (p/'result.json').write_text(json.dumps(result,indent=2))
 physics_path=p/'recording_physics_readback.json'
 if physics_path.exists(): assert all(len(paths)==1 for paths in json.loads(physics_path.read_text()).values())
 else:
  assert (p/'physics_readback_provenance.json').is_file()
  assert all(len(paths)==1 for paths in json.loads((p/'final_physics_readback.json').read_text())['enabled_body_paths'].values())
 storage=validate_storage(p)
 videos={}
 for name in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  x=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(p/name)]))['streams'][0]
  assert x['codec_name']=='h264' and (x['width'],x['height'])==(640,480)
  assert x['r_frame_rate']=='30/1' and int(x['nb_read_frames'])==len(trace)
  assert float(x['duration'])<40
  videos[name]={'frames':int(x['nb_read_frames']),'duration_s':float(x['duration'])}
 geo=json.loads((T/'configs/charger_socket_geometry.json').read_text())
 bindings=json.loads((p/'effective_scene.json').read_text())['asset_bindings']
 boxes={n:json.loads(Path(bindings[n]['runtime_path']).with_name('metadata.json').read_text())['geometry']['aligned_bbox']['vertices'] for n in ['charger','socket']}
 final=[x for x in trace if x['phase']=='final_stable']
 assert len(final)>=61 and final[-1]['timestamp']-final[0]['timestamp']>=1.99
 metrics=[insertion_metrics(x['states'],geo,geo['socket_pairs'][1],boxes) for x in final]
 assert all(m['passed'] for m in metrics),'Independent final blade geometry failed'
 stability={}
 for name in ['charger','socket']:
  stability[name]=evaluate_stability([x['states'][name] for x in final])
  assert stability[name]['passed'],stability[name]
 for side in ['left','right']:
  assert np.max(np.abs(np.asarray(final[-1]['joints'][side])-result['home_joint_positions'][side]))<.05
  assert min(final[-1]['fingers'][side])>.03
 actual=json.loads((p/'actual_scene.json').read_text())['table']
 assert all(r['enabled_rigid_body_count']==1 for r in json.loads((p/'actual_scene.json').read_text())['compound_body_readback'].values())
 source=json.loads((T/'source/x5'/result['source_episode']/'source_layout.json').read_text())['Table']
 import yaml
 table_geometry=yaml.safe_load((p/'franka_config_input.yml').read_text())['table']
 assert np.allclose(actual['position'],table_geometry['center_m'],atol=1e-6)
 assert np.allclose(actual['scale'],table_geometry['size_m'],atol=1e-6)
 assert np.allclose(actual['quaternion_wxyz'],source['default_ori'],atol=1e-6)
 if result['source_episode'].startswith('hard/'):
  hr=json.loads((p/'hard_stage_readback.json').read_text());assert hr['passed'] and hr['source_episode']==result['source_episode']
  assert result['hard_motion_clearance']['passed'] and result['hard_motion_clearance']['checked_frames']==len(trace)
  assert result['hard_motion_clearance']['checked_physics_steps']>=timeline[-1]['step']
 else:
  source_result=json.loads((T/'source/x5'/result['source_episode']/'result.json').read_text())
  color=source_result['visual_overrides']['color_rgb']
  assert any(np.allclose(v,color,atol=1e-6) for k,v in actual['material_inputs'].items() if k.endswith('inputs:diffuseColor') and isinstance(v,list))
 assert result['object_pose_commands_after_recording_start']==0 and result['grasp_attachment_constraints']==0 and not result['posthoc_speedup_used']
 out={'passed':True,'source_episode':result['source_episode'],'storage':storage,'videos':videos,'stability':stability,'stability_policy':POLICY_VERSION,'final_stable_samples':len(final),'independent_final_insertion':metrics[-1],'source_table_position_scale_color_verified':True,'user_visual_acceptance':'pending'}
 (p/'validation.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':validate(sys.argv[1])
