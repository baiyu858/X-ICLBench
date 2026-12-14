"""Reuse exact shared distractor bytes, recover absent export entries read-only."""
import hashlib,json,subprocess,time,shlex,tarfile,io,os
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=time.monotonic()
rows=[r for r in json.loads((T/'source/x5/HARD_SHA256_MANIFEST.json').read_text())['files'] if r['path'].startswith('hard_assets/')]
roots=[Path('/root/autodl-fs/ouziyi/workspace/robodojo/shared_runtime/assets/distractors'),Path('/root/autodl-fs/kangning/shared_runtime/distractors_material_v2')]
records=[];missing=[]
for row in rows:
 rel=row['path'].removeprefix('hard_assets/distractors/');found=None
 for root in roots:
  p=root/rel
  if p.is_file() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256']:found=p;break
 if found:records.append(dict(row,runtime_path=str(found.resolve()),reused=True))
 else:missing.append(row)
if missing:
 candidates={}
 p=subprocess.Popen(['rg','--files','--hidden','/root/autodl-fs/ouziyi','/root/autodl-fs/kangning','/root/autodl-tmp/ljx-f'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
 sizes={r['bytes'] for r in missing};seen=set()
 for line in p.stdout:
  f=Path(line.rstrip())
  try:
   s=f.stat()
   if s.st_size not in sizes or (s.st_dev,s.st_ino) in seen:continue
   seen.add((s.st_dev,s.st_ino));h=sha(f)
   for r in missing:
    if h==r['sha256']:candidates[r['path']]=str(f.resolve())
  except OSError:pass
 p.wait()
 remaining=[]
 for r in missing:
  if r['path'] in candidates:records.append(dict(r,runtime_path=candidates[r['path']],reused=True))
  else:remaining.append(r)
 missing=remaining
if missing:
 # The dataset's hard_assets export is absent. Original source retained the
 # identical task-local cache; every recovered file is bound to current SHA.
 original='/data0/huangyulin/workspace/ICL028_pack_objects_into_box/revisions/hard_v3_between/cache/hard_distractors'
 names=[r['path'].removeprefix('hard_assets/distractors/') for r in missing]
 cmd='tar -C '+shlex.quote(original)+' -czf - '+' '.join(map(shlex.quote,names))
 r=subprocess.run(['ssh','-F',str(T/'configs/nas.config'),'icl028-nas',cmd],capture_output=True,timeout=120)
 if r.returncode:
  (T/'reports/missing_hard_assets.json').write_text(json.dumps(dict(needed=missing,attempted_source=original,error=r.stderr.decode()),indent=2));raise RuntimeError(r.stderr.decode())
 assert sum(x['bytes'] for x in missing)<2**30
 archive=T/'assets/recovered_hard_assets.tar.gz';archive.write_bytes(r.stdout)
 dest=T/'assets/shared/distractors';dest.mkdir(exist_ok=True)
 with tarfile.open(fileobj=io.BytesIO(r.stdout),mode='r:gz') as tar:
  for m in tar.getmembers():
   assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
  tar.extractall(dest)
 for r in missing:
  f=dest/r['path'].removeprefix('hard_assets/distractors/');assert sha(f)==r['sha256'] and f.stat().st_size==r['bytes']
  records.append(dict(r,runtime_path=str(f.resolve()),reused=False,recovered_from=original+'/'+str(f.relative_to(dest))))
proof=dict(verified=True,records=records,unique_hashes=len({r['sha256'] for r in records}),reused_bytes=sum(x['bytes'] for x in records if x['reused']),downloaded_bytes=sum(x['bytes'] for x in records if not x['reused']),wall_s=time.monotonic()-start)
(T/'reports/hard_asset_migration.json').write_text(json.dumps(proof,indent=2));print(json.dumps({k:v for k,v in proof.items() if k!='records'}),flush=True)
