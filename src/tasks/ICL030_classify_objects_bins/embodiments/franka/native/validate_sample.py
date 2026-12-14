"""Independent recorded-state, data-contract and complete-video gates for ICL030."""
from pathlib import Path
from source_io import read_json
import json,hashlib,subprocess,sys,numpy as np
from semantic_success import evaluate
from success import TARGETS
B=Path(__file__).resolve().parents[1]
def validate(out):
 from icl061_finalize import finalize
 from franka_config.t32_json import align_episode,validate_json
 from validate_storage_v2 import validate_storage
 out=Path(out);result=json.loads((out/'result.json').read_text());assert result['status']=='candidate' and not result['error'],result.get('error')
 assert 60<=result['frames']<1800
 for name,h in json.loads((out/'code_sha256.json').read_text()).items():assert hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()==h,name
 effective=json.loads((out/'effective_scene.json').read_text());assert hashlib.sha256(Path(effective['original_layout']).read_bytes()).hexdigest()==effective['original_layout_sha256']
 manifest=read_json(effective['original_manifest']);frames=[json.loads(l) for l in (out/'task_trace.jsonl').read_text().splitlines()];assert len(frames)==result['frames']
 initial=frames[0]['objects'];manifest['settled_initial_state']=initial
 task=evaluate(frames,manifest);assert task['success'],task
 assert result['object_pose_commands_after_recording_start']==0 and result['grasp_attachment_constraints']==0
 # Independent source-start verification, covering all seven objects and all bins.
 source=json.loads(Path(effective['original_layout']).read_text());initial_errors=[]
 for section in ['Rigid','Geometry']:
  for group in source.get(section,{}).values():
   for inst in group:
    label=inst['label'];err=float(np.linalg.norm(np.asarray(initial[label]['position_m'])-inst['default_pos']));initial_errors.append({'label':label,'error_m':err});assert err<.025,(label,err)
 finalization=finalize(out,result['frames']);align_episode(out);storage=validate_storage(out);validate_json(out)
 videos=[]
 for name in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
  p=out/name;data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_read_frames,duration,codec_name','-of','json',str(p)],text=True))['streams'][0]
  assert data['width']==640 and data['height']==480 and data['r_frame_rate']=='30/1' and int(data['nb_read_frames'])==result['frames'] and float(data['duration'])<60 and data['codec_name']=='h264',data
  subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE);videos.append({'file':name,**data})
 stamps=np.array([f['timestamp'] for f in frames]);assert np.all(np.diff(stamps)>0) and np.max(np.abs(stamps-np.arange(len(frames))/30))<=.002001
 validation={'passed':True,'task':task,'source_initial_errors':initial_errors,'storage':storage,'videos':videos,'duration_s':result['frames']/30,'finalization':finalization,'human_visual_review':'pending','source_mapping':{'source':effective['source_episode'],'delivery':effective['delivery_relative']}}
 (out/'validation.json').write_text(json.dumps(validation,indent=2));result.update(accepted=True,robot_task_success=True,independent_task_success=True,status='completed',human_review='pending',evaluation=task,video_duration_s=result['frames']/30);(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({'passed':True,'attempt':str(out),'duration_s':result['frames']/30,'frames':result['frames']},indent=2));return validation
if __name__=='__main__':validate(sys.argv[1])
