from pathlib import Path
import tarfile,json,hashlib,subprocess,shlex,time,sys
from nas_read import NASRead
B=Path(__file__).resolve().parents[1];R='/nas/ouziyi/datasets/sim/ICL030_classify_objects_bins';start=time.monotonic();expected={x['path']:x for n in ['SHA256SUMS.jsonl','HARD_SHA256SUMS.jsonl'] for x in map(json.loads,(B/'source/x5'/n).read_text().splitlines())};partial=B/'runtime/source_metadata.tar.gz';count=0;last=None
try:
 with tarfile.open(partial,'r|gz') as t:
  for m in t:
   if not m.isfile() or m.name=='source_mapping.json':continue
   data=t.extractfile(m).read();p=B/'source/x5'/m.name
   if m.name in expected:assert hashlib.sha256(data).hexdigest()==expected[m.name]['sha256']
   p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);count+=1;last=m.name
except (EOFError,tarfile.ReadError) as e:partial_error=str(e)
recovery={'reason':'remote metadata traversal exceeded1200s; extra pathlib stat calls removed; preserve every verified full member and fetch only remaining files','partial_archive_bytes':partial.stat().st_size,'partial_archive_sha256':hashlib.sha256(partial.read_bytes()).hexdigest(),'recovered_members':count,'last_complete_member':last};(B/'reports/source_transfer_recovery.json').write_text(json.dumps(recovery,indent=2));print(recovery,flush=True)
rows=[]
with NASRead('/') as c:
 for split in ['clean','hard']:
  listing=c.list(R+'/'+split,500);eps=[e for e in listing['entries'] if e['directory']];assert len(eps)==75
  for i,e in enumerate(eps):
   ep=e['name'];dest=B/'source/x5'/split/ep;p=dest/'directory_inventory.json'
   if not p.exists():dest.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(c.list(R+'/'+split+'/'+ep,200),indent=2))
   rows.append({'split':split,'source_episode':ep,'output_episode':f'episode{i:03d}','remote':R+'/'+split+'/'+ep,'local':str(dest.relative_to(B))})
(B/'reports/source_mapping.json').write_text(json.dumps(rows,indent=2))
missing=[];selected={}
for rel,x in expected.items():
 p=Path(rel)
 if len(p.parts)!=3 or p.parts[0] not in ['clean','hard']:continue
 if p.suffix in ['.json','.yaml','.yml','.toml','.usda'] or p.name in ['seed.txt','table_texture.png']:
  selected[rel]=x;local=B/'source/x5'/rel
  if not local.exists():missing.append(rel)
  else:assert local.stat().st_size==x['bytes'] and hashlib.sha256(local.read_bytes()).hexdigest()==x['sha256'],rel
print('remaining metadata files',len(missing),flush=True)
cmd=['ssh','-F','/dev/null','-T','-p','2222','-i','/root/.ssh/id_ed25519_196_transfer','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','HostKeyAlias=zyserver-nas','ouziyi@127.0.0.1']
code="import pathlib,sys,json,tarfile; r=pathlib.Path('/nas/ouziyi/datasets/sim/ICL030_classify_objects_bins'); rows=json.load(sys.stdin); t=tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz'); [(t.add(r/p,arcname=p,recursive=False)) for p in rows]; t.close()"
archive=B/'runtime/source_metadata_remainder.tar.gz'
with archive.open('wb') as f:r=subprocess.run(cmd+['python3 -c '+shlex.quote(code)],input=json.dumps(missing).encode(),stdout=f,stderr=subprocess.PIPE,timeout=300)
assert not r.returncode,r.stderr.decode()
with tarfile.open(archive) as t:
 for m in t:
  assert m.name in missing and m.isfile();data=t.extractfile(m).read();x=selected[m.name];assert len(data)==x['bytes'] and hashlib.sha256(data).hexdigest()==x['sha256'];(B/'source/x5'/m.name).write_bytes(data)
verified=[]
for rel,x in selected.items():
 p=B/'source/x5'/rel;assert p.stat().st_size==x['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'];verified.append({'remote':R+'/'+rel,'local':str(p),'bytes':x['bytes'],'sha256':x['sha256']})
report={'complete':True,'episodes':len(rows),'files':len(verified),'bytes':sum(r['bytes'] for r in verified),'recovery_elapsed_s':time.monotonic()-start,'transport':'recovered exact-hash members from interrupted read-only tar; fetched only missing members; source directory lists read through read-only SFTP','verified_files':verified,'recovery':recovery};(B/'reports/source_inventory_summary.json').write_text(json.dumps(report,indent=2));print('SOURCE_ALL150_VERIFIED',len(verified),flush=True)
