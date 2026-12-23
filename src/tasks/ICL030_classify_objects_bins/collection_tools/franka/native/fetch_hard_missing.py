from pathlib import Path
import json,hashlib,time
from nas_read import NASRead
from nas_sim_readonly import string
B=Path(__file__).resolve().parents[1];m=json.loads((B/'reports/hard_assets_resolution.json').read_text());out=[]
with NASRead('/') as c:
 for r in m['missing']:
  source='/data0/huangyulin/workspace/ICL030_classify_objects_bins/cache/hard_distractors/'+r['relative'];dest=B/'assets/shared/hard_distractors'/r['relative'];dest.parent.mkdir(parents=True,exist_ok=True)
  try:
   size=c.request(17,string(c.scoped_path(source)))[1].attrs()['size'];receipt=c.download(source,size+1,str(dest),expected_sha256=r['sha256'],read_chunk_size=131072);out.append(dict(r,source=source,status='verified_download',bytes=size,receipt=receipt))
  except OSError as e:out.append(dict(r,source=source,status='missing_at_recorded_source',error=str(e)))
  (B/'reports/hard_missing_fetch.json').write_text(json.dumps(out,indent=2));print(out[-1]['relative'],out[-1]['status'],flush=True)
