"""Make compatible review copies without changing the collected pilot payload."""
import base64,concurrent.futures,hashlib,json,subprocess,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
O=Path('/root/icl_runtime_pool/ICL003_stack_blocks_three/attempts/clean_episode_000_pilot_try02')
P=Path('/root/icl_runtime_pool/ICL003_stack_blocks_three/previews/clean_episode_000_browser_v1')
NAMES=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(name):
 dst=P/name;assert not dst.exists()
 subprocess.run(['ffmpeg','-v','error','-n','-threads','2','-i',str(O/name),'-map','0:v:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-profile:v','main','-level:v','3.0','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
 s=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_streams','-of','json',str(dst)],text=True))['streams'][0]
 assert (s['codec_name'],s['profile'],s['pix_fmt'],s['width'],s['height'],s['r_frame_rate'],int(s['nb_read_frames']),float(s['duration']))==('h264','Main','yuv420p',640,480,'30/1',417,13.9)
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(dst),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 b=dst.read_bytes();assert b.find(b'moov')<b.find(b'mdat')
 return name,dict(source_sha256=sha(O/name),preview_sha256=sha(dst),size=dst.stat().st_size,stream={k:s[k] for k in ['codec_name','profile','pix_fmt','width','height','r_frame_rate','nb_read_frames','duration']},faststart=True,fully_decoded=True)
def main():
 P.mkdir(parents=True,exist_ok=False)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:videos=dict(pool.map(encode,NAMES))
 audit=json.loads((T/'reports/pilot_configuration_recheck.json').read_text());assert audit['recording_checks_passed']
 (P/'configuration_check.json').write_text(json.dumps(audit,indent=2)+'\n')
 receipt=dict(time=time.time(),new_simulation_source=str(O),role='browser review derivatives of newly simulated try02; not a new physical attempt',source_recording_unchanged=True,temporal_or_camera_changes=False,reencoded=True,encoding=dict(codec='H.264',profile='Main',crf=18,pix_fmt='yuv420p',faststart=True),videos=videos,user_acceptance='pending')
 (P/'preview_provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')
 blocks=''.join('<section><h2>'+n+'</h2><video controls preload="metadata" width="640" src="'+n+'"></video></section>' for n in NAMES)
 (P/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>ICL003 新跑样片</title><style>body{font-family:sans-serif;max-width:1000px;margin:24px auto}video{max-width:100%}</style><h1>ICL003 新跑样片：clean/episode_000</h1><p>同一新跑物理采集的兼容预览，五路各417帧，13.9秒，640×480，30FPS。</p>'+blocks+'</html>')
 embedded=base64.b64encode((P/'video.mp4').read_bytes()).decode('ascii')
 (P/'head_standalone.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>ICL003 主视角</title><h1>ICL003 本轮新跑主视角</h1><p>417帧 / 13.9秒 / 640×480 / 30FPS；H.264 Main兼容预览。</p><video controls width="640" src="data:video/mp4;base64,'+embedded+'"></video></html>')
 manifest={str(p.relative_to(P)):dict(size=p.stat().st_size,sha256=sha(p)) for p in sorted(P.rglob('*')) if p.is_file()}
 report=dict(local_path=str(P),manifest=manifest,manifest_id=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),videos=videos,recording_checks_passed=True,human_acceptance='pending')
 (T/'reports/browser_preview_local.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(path=str(P),files=len(manifest),bytes=sum(x['size'] for x in manifest.values()),profiles={k:v['stream']['profile'] for k,v in videos.items()}),indent=2))
if __name__=='__main__':main()
