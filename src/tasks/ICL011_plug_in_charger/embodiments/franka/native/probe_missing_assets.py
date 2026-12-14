import sys,json,time
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
T=Path(__file__).resolve().parents[1];rows=[]
with ReadOnlySFTP(root='/',connect_timeout=30) as c:
 for p in ['/nas/ouziyi/RoboDojo','/nas/ouziyi/RoboDojo/robodojo/shared_runtime/assets/distractors/models/headphones/object.usdc','/nas/ouziyi/RoboDojo/shared_runtime/assets/distractors/models/headphones/object.usdc','/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors/models/headphones/object.usdc','/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors/models/eraser/object.usdc']:
  try:
   if p.endswith('RoboDojo'):r=c.list(p,100)
   else:r={'resolved':c.scoped_path(p)};data=c.read_bytes(p,1);r['readable']=bool(data)
   rows.append({'path':p,'status':'found','result':r})
  except OSError as e:rows.append({'path':p,'status':'missing','error':str(e)})
  (T/'reports/missing_asset_probe.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
