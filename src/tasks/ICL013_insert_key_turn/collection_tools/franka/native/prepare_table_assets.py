import json,hashlib,os,sys,signal
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f');from nas_sim_readonly import ReadOnlySFTP
T=Path(__file__).resolve().parents[1];rows=[x for x in json.load(open('/root/autodl-tmp/ljx-f/resource_audit_011_014/table_remote.json')) if '/'+T.name+'/' in x['path']];index={};want={x['sha256'] for x in rows}
roots=[Path('/autodl-fs/data/ouziyi/workspace/robodojo/task_packages/T13_insert_key_turn/reports'),Path('/root/autodl-tmp/ljx-f/fs_mirror/official')]
for root in roots:
 for p in root.rglob('*.png'):
  if not p.is_file() or p.is_symlink():continue
  h=hashlib.sha256(p.read_bytes()).hexdigest()
  if h in want:index[h]=p
out=[];signal.alarm(600)
with ReadOnlySFTP(root='/',connect_timeout=20) as c:
 for row in rows:
  rel=Path(row['path']).relative_to('/nas/ouziyi/datasets/sim/'+T.name);dest=T/'source/x5'/rel;dest.parent.mkdir(parents=True,exist_ok=True);sha=row['sha256']
  if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==sha;method='already_present'
  elif sha in index:
   p=index[sha]
   if p.stat().st_dev==dest.parent.stat().st_dev:os.link(p,dest);method='reused_verified_hardlink'
   else:dest.write_bytes(p.read_bytes());method='reused_verified_copy'
  else:
   c.download(row['path'],row['bytes'],str(dest),expected_sha256=sha,read_chunk_size=131072);method='downloaded_exact_source'
  index[sha]=dest;out.append(dict(source=row['path'],destination=str(dest),sha256=sha,bytes=dest.stat().st_size,method=method));print(rel,method,flush=True)
(T/'reports/table_assets.json').write_text(json.dumps(dict(complete=True,files=out,unique_bytes=sum(index[h].stat().st_size for h in want)),indent=2))
