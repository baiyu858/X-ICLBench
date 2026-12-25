import gzip,hashlib,json,os,time
from pathlib import Path
B=Path('/root/autodl-tmp/codex-auth-switch-plan-20261116/backup-163826')
manifest=json.loads((B/'manifest.sha256.json').read_text())
report=Path(__file__).resolve().parent.parent/'reports/backup_recompression.json'
rows=[]
for p in sorted(B.rglob('*.gz'),key=lambda p:p.stat().st_size,reverse=True):
 if p.stat().st_size<8*2**20:continue
 st=p.stat();assert st.st_nlink==1
 key=str(p.relative_to(B))[:-3];expected=manifest.get(key)
 if not expected:continue
 tmp=p.with_name(p.name+'.recompressing');h=hashlib.sha256()
 with gzip.open(p,'rb') as src,tmp.open('wb') as raw:
  with gzip.GzipFile(filename=p.name[:-3],mode='wb',fileobj=raw,compresslevel=9,mtime=int(st.st_mtime)) as dst:
   while chunk:=src.read(8*2**20):h.update(chunk);dst.write(chunk)
  raw.flush();os.fsync(raw.fileno())
 assert h.hexdigest()==expected,(p,'original SHA mismatch')
 verify=hashlib.sha256()
 with gzip.open(tmp,'rb') as f:
  while chunk:=f.read(8*2**20):verify.update(chunk)
 assert verify.hexdigest()==expected
 new=tmp.stat().st_size
 if new<st.st_size:
  os.chmod(tmp,st.st_mode&0o777);os.utime(tmp,ns=(st.st_atime_ns,st.st_mtime_ns));os.replace(tmp,p)
 else:tmp.unlink();new=st.st_size
 row={'path':str(p),'old_bytes':st.st_size,'new_bytes':new,'freed_bytes':st.st_size-new,'original_sha256':expected,'verified':True};rows.append(row)
 report.write_text(json.dumps({'time':time.time(),'method':'gzip level 1 to level 9, original manifest plus full decompression validation','files':rows,'saved_bytes':sum(r['freed_bytes'] for r in rows)},indent=2))
 print(json.dumps(row),flush=True)
