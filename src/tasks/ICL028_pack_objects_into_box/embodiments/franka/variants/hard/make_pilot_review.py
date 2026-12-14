"""Create review images from actual recorded cameras; never mark review passed."""
import io,json,subprocess,sys
from pathlib import Path
from PIL import Image,ImageDraw
out=Path(sys.argv[1]).resolve()
assert out.parent==Path('/root/icl_runtime_pool/ICL028_pack_objects_into_box/attempts')
r=json.loads((out/'result.json').read_text());assert r['writers_closed']
trace=[json.loads(x) for x in (out/'object_trace.jsonl').read_text().splitlines()]
ids=[0]
for label in ['blue_arch','green_long','green_small','red_small','cyan_small']:
 candidates=[i for i,x in enumerate(trace) if x['phase']=='release_'+label]
 if candidates:ids.append(candidates[-1])
ids.append(len(trace)-1);ids=sorted(set(ids))
names=['video.mp4','video_left_front.mp4','video_right_front.mp4','video_left_wrist.mp4','video_right_wrist.mp4']
sheet=Image.new('RGB',(320*len(names),264*len(ids)),(22,24,28));draw=ImageDraw.Draw(sheet)
for row,i in enumerate(ids):
 for col,name in enumerate(names):
  data=subprocess.check_output(['ffmpeg','-v','error','-ss',str(i/30),'-i',str(out/name),'-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-'])
  im=Image.open(io.BytesIO(data)).convert('RGB').resize((320,240));sheet.paste(im,(col*320,row*264+24));draw.text((col*320+4,row*264+5),f'{name} | {i/30:.2f}s {trace[i]["phase"]}',fill='white')
sheet.save(out/'pilot_contact_sheet.jpg',quality=92)
html='<!doctype html><meta charset="utf-8"><title>ICL028 fresh pilot</title><style>body{background:#17191c;color:#eee;font:16px sans-serif}video{width:min(640px,95vw)}section{display:inline-block;vertical-align:top;margin:10px}img{max-width:100%}</style>'
html+=f'<h1>ICL028 本次新跑样片</h1><p>来源 {r["source_episode"]}；视频 {r["frames"]/30:.3f}s；对应上限 {r["duration_limit_s"]:.3f}s。五路原始同步相机，未加速。</p>'
for name in names:html+=f'<section><p>{name}</p><video controls preload="metadata" src="{name}"></video></section>'
html+='<p><img src="pilot_contact_sheet.jpg"></p>'
(out/'preview.html').write_text(html)
print(json.dumps(dict(sheet=str(out/'pilot_contact_sheet.jpg'),sample_frames=ids,html=str(out/'preview.html')),indent=2))
