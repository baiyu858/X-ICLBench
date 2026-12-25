"""Read-only remote metadata bundling using the established NAS tunnel. No remote writes."""
import subprocess,json,shlex,tarfile,time,hashlib,os
from pathlib import Path
B=Path(__file__).resolve().parents[1];start=time.monotonic()
CMD=['ssh','-F','/dev/null','-T','-p','2222','-i','/root/.ssh/id_ed25519_196_transfer','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','HostKeyAlias=zyserver-nas','ouziyi@127.0.0.1']
code=r'''
import pathlib,json,tarfile,sys,io,hashlib
r=pathlib.Path('/nas/ouziyi/datasets/sim/ICL030_classify_objects_bins');missing=set(json.loads(sys.stdin.read()));rows=[]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for split in ['clean','hard']:
  eps=sorted(p for p in (r/split).iterdir() if p.is_dir());assert len(eps)==75
  for i,p in enumerate(eps):
   entries=[]
   for f in sorted(p.iterdir()):
    st=f.stat();entries.append({'name':f.name,'size':st.st_size,'directory':f.is_dir()})
    if f.is_file() and (str(f.relative_to(r)) in missing):t.add(f,arcname=str(f.relative_to(r)),recursive=False)
   data=json.dumps({'path':str(p),'entries':entries,'truncated':False},indent=2).encode();info=tarfile.TarInfo(str(p.relative_to(r))+'/directory_inventory.json');info.size=len(data);t.addfile(info,io.BytesIO(data))
   rows.append({'split':split,'source_episode':p.name,'output_episode':f'episode{i:03d}','remote':str(p),'local':'source/x5/'+str(p.relative_to(r))})
 data=json.dumps(rows,indent=2).encode();info=tarfile.TarInfo('source_mapping.json');info.size=len(data);t.addfile(info,io.BytesIO(data))
'''
# Select complete source scene/config evidence, excluding per-step replay traces.
selected=[];expected={}
for name in ['SHA256SUMS.jsonl','HARD_SHA256SUMS.jsonl']:
 for x in map(json.loads,(B/'source/x5'/name).read_text().splitlines()):
  rel=x['path'];p=Path(rel)
  if len(p.parts)!=3 or p.parts[0] not in ['clean','hard']:continue
  if p.suffix in ['.json','.yaml','.yml','.toml','.usda'] or p.name in ['seed.txt','table_texture.png']:
   expected[rel]=x;local=B/'source/x5'/rel
   if not local.exists():selected.append(rel)
   else:assert hashlib.sha256(local.read_bytes()).hexdigest()==x['sha256'],rel
bundle=B/'runtime/source_metadata.tar.gz'
with bundle.open('wb') as f:
 r=subprocess.run(CMD+['python3 -c '+shlex.quote(code)],input=json.dumps(selected).encode(),stdout=f,stderr=subprocess.PIPE,timeout=1200)
assert r.returncode==0,r.stderr.decode()
with tarfile.open(bundle) as t:
 for m in t:
  assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
  dest=B/'reports/source_mapping.json' if m.name=='source_mapping.json' else B/'source/x5'/m.name
  data=t.extractfile(m).read()
  if m.name in expected:assert hashlib.sha256(data).hexdigest()==expected[m.name]['sha256']
  dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
verified=[]
for rel,x in expected.items():
 p=B/'source/x5'/rel;assert p.stat().st_size==x['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'],rel
 verified.append({'remote':'/nas/ouziyi/datasets/sim/ICL030_classify_objects_bins/'+rel,'local':str(p),'bytes':x['bytes'],'sha256':x['sha256']})
report={'complete':True,'episodes':len(json.loads((B/'reports/source_mapping.json').read_text())),'files':len(verified),'bytes':sum(x['bytes'] for x in verified),'elapsed_s':time.monotonic()-start,'transport':'single read-only remote tar stream through existing NAS tunnel; exact source hash verification','verified_files':verified,'bundle_bytes':bundle.stat().st_size}
(B/'reports/source_inventory_summary.json').write_text(json.dumps(report,indent=2));bundle.unlink();print({k:v for k,v in report.items() if k!='verified_files'},flush=True)
