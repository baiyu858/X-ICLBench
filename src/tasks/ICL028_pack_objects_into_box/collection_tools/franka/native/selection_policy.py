"""Recheck source hashes and missing delivery before a new physical attempt."""
import hashlib,json,shlex,subprocess,os
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def assert_missing(row,live=True):
 audit=json.loads((T/'reports/current_existing_delivery_audit.json').read_text());match=next(r for r in audit['rows'] if r['source_episode']==row['source_episode']);assert match['status']=='missing'
 if live:
  code="import pathlib,hashlib,json\nr=json.loads("+repr(json.dumps(dict(source=row['source_episode'],target=row['delivery_nas'],files={k:v for k,v in row['source_files_sha256'].items() if k in ['source_layout.json','layout_manifest.json','scene_profile.json']})))+")\nassert not pathlib.Path(r['target']).exists(), 'New delivery exists; refresh mapping'\nfor n,h in r['files'].items():assert hashlib.sha256((pathlib.Path(r['source'])/n).read_bytes()).hexdigest()==h,n\nprint('source_fresh_and_target_missing')"
  env=os.environ.copy()
  for key in ['LD_LIBRARY_PATH','LD_PRELOAD','PYTHONPATH','PYTHONHOME']:env.pop(key,None)
  result=subprocess.run(['/usr/bin/ssh','-F',str(T/'configs/nas.config'),'icl028-nas','python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=180,env=env)
  assert result.returncode==0,result.stderr[-2000:]
 return True
