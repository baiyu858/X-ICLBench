from pathlib import Path
import json,os
from validate_independent import validate
from sample_admission import P,T,save
out=P/'review/hard/episode_003'
proof=json.loads((T/'reports/existing_sample_full_sha256.json').read_text());assert proof['passed']
for p in (out/'extensions').iterdir():
 q=out/p.name
 if p.is_file() and not q.exists():os.link(p,q)
rows=json.loads((T/'reports/source_output_mapping.json').read_text())['rows'];row=next(r for r in rows if r['source_episode']=='hard/episode003')
# Preserve the remote original report before independent local recomputation.
p=out/'independent_validation.json';saved=out/'nas_original_independent_validation.json'
if not saved.exists():os.link(p,saved);p.unlink()
r=validate(out,row);save(T/'reports/reused_sample_independent_validation.json',r);print(json.dumps(r,indent=2));assert r['passed']
