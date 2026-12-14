import pathlib,json,subprocess,hashlib,tarfile,time,os
B=pathlib.Path(__file__).resolve().parents[1];rows=json.loads((B/'reports/hard_assets_resolution.json').read_text())['missing'];start=time.monotonic()
cmd=['ssh','-F','/dev/null','-T','-p','41325','-i','/root/.ssh/id_ed25519_zyserver_migration','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15','root@connect.westb.seetacloud.com','/root/miniconda3/bin/python','-']
code='''from pathlib import Path
import sys,json,hashlib,tarfile,io
root=Path('/root/autodl-tmp/ouziyi/workspace/robodojo/shared_runtime/assets/distractors/material_preserved_v2b_20261107');requested=ROWS
results=[];total=0
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 def add(name,raw):
  i=tarfile.TarInfo(name);i.size=len(raw);t.addfile(i,io.BytesIO(raw))
 for row in requested:
  p=root/row['relative'];r=dict(row,source=str(p))
  if not p.is_file():r['status']='missing'
  else:
   raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest();r.update(remote_sha256=h,bytes=len(raw),status='match' if h==row['sha256'] else 'hash_mismatch')
   if r['status']=='match':total+=len(raw);add(row['relative'],raw)
  results.append(r)
 probes={}
 for p in [Path('/root/autodl-tmp/ouziyi/workspace/robodojo/task_packages/T14_fasten_screws'),Path('/root/autodl-tmp/ouziyi/T14_fasten_screws'),Path('/root/autodl-tmp/ouziyi/workspace/RoboDojo/task/RoboDojo/tasks/fasten_screws.py')]:
  try:
   probes[str(p)]=[x.name for x in p.iterdir()] if p.is_dir() else {'bytes':p.stat().st_size}
   if p.is_dir() and p.name=='T14_fasten_screws':
    for f in sorted(p.rglob('*')):
     if f.is_file() and f.suffix in ['.py','.yml','.yaml','.md','.json'] and any(x in f.relative_to(p).parts for x in ['tools','configs','config','src']) and f.stat().st_size<4*1024*1024:add('source_code/'+str(f.relative_to(p)),f.read_bytes())
  except Exception as e:probes[str(p)]={'error':str(e)}
 add('ASSET_TRANSFER_MANIFEST.json',json.dumps({'files':results,'total_bytes':total,'implementation_probes':probes,'remote_disk_writes':0}).encode())
'''.replace('ROWS',repr(rows))
archive=B/'assets/exact_hard_transfer.tar.gz'
with archive.open('wb') as f:r=subprocess.run(cmd,input=code.encode(),stdout=f,stderr=subprocess.PIPE,timeout=300)
if r.returncode:raise RuntimeError(r.stderr.decode())
with tarfile.open(archive,'r:gz') as t:
 for m in t:
  p=pathlib.PurePosixPath(m.name);assert not p.is_absolute() and '..' not in p.parts and m.isfile();raw=t.extractfile(m).read()
  if m.name=='ASSET_TRANSFER_MANIFEST.json':manifest=json.loads(raw);continue
  if p.parts[0]=='source_code':dst=B/'source/implementation'/pathlib.Path(*p.parts[1:]);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw);continue
  h=hashlib.sha256(raw).hexdigest();expected=next(x['sha256'] for x in rows if x['relative']==m.name);assert h==expected
  blob=B/'assets/shared/content'/h
  if not blob.exists():blob.write_bytes(raw)
  dst=B/'assets/shared/hard_distractors'/m.name;dst.parent.mkdir(parents=True,exist_ok=True)
  if not dst.exists():os.link(blob,dst)
  assert hashlib.sha256(dst.read_bytes()).hexdigest()==expected
manifest.update(seconds=time.monotonic()-start,archive_bytes=archive.stat().st_size,host='t32-41325',verified_downloads=True)
(B/'reports/exact_hard_transfer.json').write_text(json.dumps(manifest,indent=2));print({k:v for k,v in manifest.items() if k!='files'},flush=True)
