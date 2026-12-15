import subprocess,json,pathlib,hashlib,tarfile,time,io
B=pathlib.Path(__file__).resolve().parents[1];start=time.monotonic();known={str(p.relative_to(B/'source/x5')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (B/'source/x5').rglob('*') if p.is_file() and p.name!='directory_inventory.json'}
cmd=['ssh','-F','/dev/null','-T','-i','/root/.ssh/id_ed25519_zyserver_migration','-i','/root/.ssh/zyserver_transfer_ed25519','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=20','-o','ProxyCommand=/usr/local/bin/tailscale nc %h %p','linjiongxiao@100.81.143.109','python3','-']
code='''import pathlib,json,hashlib,tarfile,sys,io,time
root=pathlib.Path('/nas/ouziyi/datasets/sim/ICL014_fasten_screws');known=KNOWN
rows=[];eps=[]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 def add(name,raw):
  info=tarfile.TarInfo(name);info.size=len(raw);t.addfile(info,io.BytesIO(raw))
 for split in ['clean','hard']:
  dirs=sorted(p for p in (root/split).iterdir() if p.is_dir() and not p.name.startswith('.'));assert len(dirs)==75
  for i,ep in enumerate(dirs):
   rel=str(ep.relative_to(root));eps.append({'source':rel,'delivery':split+f'/episode{i:03d}'})
   listing=[]
   for p in sorted(ep.iterdir()):
    st=p.stat();listing.append({'name':p.name,'size':st.st_size,'directory':p.is_dir()})
    if not p.is_file() or p.suffix not in ['.json','.yml','.yaml','.usda','.mdl','.png','.jpg']:continue
    if p.name=='arm_assignments.json':continue
    raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest();name=str(p.relative_to(root));reuse=known.get(name)==h
    rows.append({'source':str(p),'relative':name,'bytes':len(raw),'sha256':h,'method':'reused' if reuse else 'downloaded'})
    if not reuse:add(name,raw)
   add(rel+'/directory_inventory.json',json.dumps(listing).encode())
 add('TRANSFER_MANIFEST.json',json.dumps({'files':rows,'episodes':eps,'remote_readonly':True,'remote_disk_writes':0}).encode())
'''.replace('KNOWN',repr(known))
archive=B/'source/source_metadata_transfer.tar.gz'
with archive.open('wb') as f:r=subprocess.run(cmd,input=code.encode(),stdout=f,stderr=subprocess.PIPE,timeout=600)
if r.returncode:raise RuntimeError(r.stderr.decode())
with tarfile.open(archive,'r:gz') as t:
 for m in t:
  p=pathlib.PurePosixPath(m.name);assert not p.is_absolute() and '..' not in p.parts and m.isfile()
  dst=B/'source/x5'/m.name
  if dst.name=='directory_inventory.json':dst=dst.with_name('batch_directory_inventory.json')
  dst.parent.mkdir(parents=True,exist_ok=True);raw=t.extractfile(m).read()
  if dst.exists() and dst.read_bytes()!=raw:raise RuntimeError('Refuse changed existing input '+str(dst))
  dst.write_bytes(raw)
m=json.loads((B/'source/x5/TRANSFER_MANIFEST.json').read_text())
for r in m['files']:
 p=B/'source/x5'/r['relative'];raw=p.read_bytes();assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256']
m.update(seconds=time.monotonic()-start,archive_bytes=archive.stat().st_size,source_files_bytes=sum(r['bytes'] for r in m['files']),verified=True)
(B/'reports/source_transfer_complete.json').write_text(json.dumps(m,indent=2));print({k:v for k,v in m.items() if k not in ['files','episodes']},flush=True)
