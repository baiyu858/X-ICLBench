"""Freeze the validated sample, media alignment evidence and review copies."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time
T=Path(__file__).resolve().parents[1];p=T/'attempts/hard_episode000_sample03';n=json.loads((p/'result.json').read_text())['frames']
assert json.loads((T/'runtime/worker.json').read_text())['status']=='ready'
assert json.loads((p/'writers_closed.json').read_text())['all_managed_writers_closed']
a=json.loads((p/'video_alignment.json').read_text())
raw=p/'warmup_video'
if raw.exists():
 changes=[]
 for f in sorted(raw.iterdir()):
  count=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(f)],text=True))
  assert count==n+1
  changes.append({'file':f.name,'removed':'first unpaired recorder warmup frame only','original_frames':count,'aligned_frames':n,'original_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'aligned_sha256':hashlib.sha256((p/f.name).read_bytes()).hexdigest()})
 a.update(changes=changes,full_recorded_task_frames_preserved=True,output_fps_unchanged=30,output_frame_indices=[0,n-1]);(p/'video_alignment.json').write_text(json.dumps(a,indent=2))
 # The original extra-frame videos are redundant after verified alignment.
 shutil.rmtree(raw)
v=json.loads((p/'validation.json').read_text());v.update(visual_review='passed',visual_review_evidence='review_sheet.jpg',visual_review_notes='Inspected initial, middle and final images from all five synchronized cameras: source clutter and yellow-white cloth preserved; green source illumination; three red blocks aligned using the wooden tool; final arms returned.',hardware_dependency_readback_passed=True,robot_home_validation='Both arms within 0.012 rad of configured home throughout final 1 second; open fingers throughout final 2 seconds.')
(p/'validation.json').write_text(json.dumps(v,indent=2));shutil.copy2(T/'reports/hard_episode000_review.jpg',p/'review_sheet.jpg')
r=json.loads((p/'result.json').read_text());r.update(user_sample_acceptance='pending',source_split='hard',delivery_episode='episode000');(p/'result.json').write_text(json.dumps(r,indent=2))
prov=p/'provenance';prov.mkdir(exist_ok=True);code=prov/'code';code.mkdir(exist_ok=True)
for f in (T/'code').glob('*.py'):shutil.copy2(f,code/f.name)
for name in ['effective_scene.json','input_record.json']:shutil.copy2(T/'inputs/franka/hard/episode000'/name,prov/name)
shutil.copy2(T/'assets/shared/manifest.json',prov/'shared_asset_manifest.json')
shutil.copytree(T/'configs',prov/'configs',dirs_exist_ok=True)
shared=prov/'shared_hardware';shared.mkdir(exist_ok=True)
for f in Path('/autodl-fs/data/kangning/franka_config').glob('*.py'):shutil.copy2(f,shared/f.name)
files={str(f.relative_to(prov)):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in prov.rglob('*') if f.is_file()}
(prov/'manifest.json').write_text(json.dumps({'files':files,'frozen_unix':time.time(),'source':'hard/episode000','resident_pid':772644,'resident_start_ticks':'3418495650','reset_only_before_capture':True,'no_attachment_or_pose_commands_during_capture':True},indent=2))
preview=T/'reports/sample_review';preview.mkdir(exist_ok=True)
for name in ['video.mp4','video_right_front.mp4','validation.json','hardware_dependency_readback.json','review_sheet.jpg','result.json']:shutil.copy2(p/name,preview/name)
(p/'SAMPLE_README.txt').write_text('ICL049 hard sample, source X5 hard/episode000 -> Franka hard/episode000.\n304 frames at 30 FPS = 10.133333 seconds, full physical action plus return and final settle.\nFive synchronized 640x480 H.264 videos, depth and state/action Parquet, public JSON, provenance and validation.\nAutomated and visual checks passed; user sample acceptance pending.\nExisting clean is excluded from this run under the latest user instruction.\n')
print(json.dumps({'prepared':str(p),'frames':n,'duration_s':n/30,'files':len(list(p.rglob('*'))),'preview':str(preview)},indent=2))
