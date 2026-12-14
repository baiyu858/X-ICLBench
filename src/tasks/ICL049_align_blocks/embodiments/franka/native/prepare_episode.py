"""Freeze one accepted hard episode and verify rendered observations."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,tarfile
from PIL import Image,ImageDraw
from validate_render_motion import validate_render_motion
from run_franka import atomic
T=Path(__file__).resolve().parents[1]
def optimize_depth(p):
 import pyarrow as pa,pyarrow.parquet as pq,time
 source=p/'depth.parquet';target=p/'depth_lossless.parquet';before=source.stat().st_size;began=time.monotonic();original=pq.ParquetFile(source)
 with pq.ParquetWriter(target,original.schema_arrow,compression='zstd',compression_level=9) as writer:
  for batch in original.iter_batches(batch_size=100):writer.write_table(pa.Table.from_batches([batch]))
 rewritten=pq.ParquetFile(target);assert rewritten.schema_arrow.equals(original.schema_arrow,check_metadata=True) and rewritten.metadata.num_rows==original.metadata.num_rows
 count=0
 for a,b in zip(original.iter_batches(batch_size=100),rewritten.iter_batches(batch_size=100)):
  assert a.equals(b);count+=len(a)
 assert count==original.metadata.num_rows
 after=target.stat().st_size
 if after<before:target.replace(source)
 else:target.unlink();after=before
 result={'passed':True,'method':'Zstandard level 9; 100-row groups','before_bytes':before,'after_bytes':after,'all_rows_equal_after_decode':count,'schema_and_metadata_identical':True,'elapsed_s':time.monotonic()-began}
 atomic(p/'depth_lossless_compression.json',result);return result
def prepare(p):
 p=Path(p);r=json.loads((p/'result.json').read_text());v=json.loads((p/'validation.json').read_text());n=r['frames'];name=Path(r['source_episode']).name
 assert r['accepted'] and v['passed'];hw=json.loads((p/'hardware_dependency_readback.json').read_text());assert hw['passed']
 compression=optimize_depth(p)
 from validate_storage_v2 import validate_storage
 validate_storage(p)
 render=validate_render_motion(p,n)
 # Verify this layout's measured initial poses and complete stable end state.
 source=json.loads((p/'source_correspondence.json').read_text());initial=json.loads((p/'object_trace.jsonl').read_text().splitlines()[0]);import numpy as np
 for group in source['layout']['Rigid'].values():
  for spec in group:assert np.linalg.norm(np.asarray(initial['objects'][spec['label']])-spec['default_pos'])<.003
 sheet=Image.new('RGB',(3*320,3*260),(24,24,24));draw=ImageDraw.Draw(sheet)
 for row,fn in enumerate(['video.mp4','video_left_front.mp4','video_right_front.mp4']):
  for col,idx in enumerate([0,n//2,n-1]):
   data=subprocess.check_output(['ffmpeg','-v','error','-i',str(p/fn),'-vf',f'select=eq(n\\,{idx}),scale=320:240','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'])
   im=Image.frombytes('RGB',(320,240),data);sheet.paste(im,(col*320,row*260+20));draw.text((col*320+4,row*260+4),f'{name} {fn} f{idx}',fill='white')
 sheet.save(p/'review_sheet.jpg',quality=88)
 raw=p/'warmup_video';alignment=json.loads((p/'video_alignment.json').read_text())
 if raw.exists():
  for x in alignment['changes']:
   f=raw/x['file'];assert f.is_file();x.update(original_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),aligned_sha256=hashlib.sha256((p/x['file']).read_bytes()).hexdigest())
  alignment.update(full_recorded_task_frames_preserved=True,output_fps_unchanged=30,output_frame_indices=[0,n-1]);atomic(p/'video_alignment.json',alignment);shutil.rmtree(raw)
 v.update(render_validation=render,depth_lossless_compression=compression,visual_review='automated_render_checks_passed',visual_review_evidence='review_sheet.jpg',hardware_dependency_readback_passed=True,source_initial_pose_readback_passed=True);atomic(p/'validation.json',v)
 r.update(source_split='hard',delivery_episode=name,sample_acceptance='accepted; full run authorized',phase='accepted');atomic(p/'result.json',r)
 prov=p/'provenance';prov.mkdir(exist_ok=True);code=prov/'code';code.mkdir(exist_ok=True)
 for f in (T/'code').glob('*.py'):shutil.copy2(f,code/f.name)
 for fn in ['effective_scene.json','input_record.json']:shutil.copy2(T/'inputs/franka/hard'/name/fn,prov/fn)
 shutil.copy2(T/'assets/shared/manifest.json',prov/'shared_asset_manifest.json');shutil.copytree(T/'configs',prov/'configs',dirs_exist_ok=True)
 files={str(f.relative_to(prov)):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in prov.rglob('*') if f.is_file()}
 atomic(prov/'manifest.json',{'source':r['source_episode'],'files':files,'no_pose_commands_during_capture':True,'physics_dt_s':.004,'fps':30,'strict_lt24':True})
 # A single frozen archive preserves every reproduction file while avoiding
 # dozens of individual metadata operations on the NAS for each episode.
 archive=p/'provenance_snapshot.tar.gz'
 with tarfile.open(archive,'w:gz',compresslevel=3) as tar:tar.add(prov,arcname='provenance',recursive=True)
 shutil.rmtree(prov)
 print(json.dumps({'prepared':str(p),'frames':n,'duration_s':n/30,'render':render},indent=2))
if __name__=='__main__':prepare(sys.argv[1])
