"""Find exact local asset content first, fetch only missing original source files."""
import hashlib,json,os,shlex,subprocess,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
REMOTE='/data0/huangyulin/workspace/ICL028_pack_objects_into_box'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def ssh(cmd,**kw):return subprocess.run(['ssh','-F',str(T/'configs/nas.config'),'icl028-nas',cmd],check=True,capture_output=True,**kw)
start=time.monotonic()
expected=json.loads((T/'logs/replay_context_inspection.txt').read_text())
sizes={}
for line in (T/'logs/original_asset_files.txt').read_text().splitlines():
 if line.startswith('RoboDojo/'):
  p,n=line.rsplit(' ',1);sizes['assets/Object/'+p]=int(n)
by_size={}
for p,n in sizes.items():by_size.setdefault(n,[]).append(p)
matches={};tested=0;seen=set()
roots=['/root/autodl-tmp/ljx-f','/root/autodl-fs/ouziyi','/root/autodl-fs/ljx-f','/root/autodl-fs/kangning','/root/ljx-f/sim_migration_20261123']
pr=subprocess.Popen(['rg','--files','--hidden',*roots],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
for line in pr.stdout:
 p=Path(line.rstrip())
 try:
  st=p.stat()
  if st.st_size not in by_size or (st.st_dev,st.st_ino) in seen:continue
  seen.add((st.st_dev,st.st_ino));h=sha(p);tested+=1
  for rel in by_size[st.st_size]:
   if h==expected[rel]:matches.setdefault(rel,str(p.resolve()))
 except OSError:continue
pr.wait();scan_s=time.monotonic()-start
missing=[p for p in sizes if p not in matches]
assert sum(sizes[p] for p in missing)<2**30,'Report >1GiB before download'
shared=T/'assets/shared';shared.mkdir(parents=True,exist_ok=True)
if missing:
 cmd='tar -C '+shlex.quote(REMOTE)+' -czf - '+' '.join(shlex.quote(p) for p in missing)
 data=ssh(cmd).stdout
 archive=T/'assets/original_assets_download.tar.gz';archive.write_bytes(data)
 subprocess.run(['tar','-xzf',str(archive),'-C',str(shared),'--strip-components=1'],check=True)
records=[]
for rel,n in sizes.items():
 p=Path(matches[rel]) if rel in matches else shared/rel.removeprefix('assets/')
 assert p.stat().st_size==n and sha(p)==expected[rel],rel
 records.append(dict(source=REMOTE+'/'+rel,source_relative=rel,runtime_path=str(p.resolve()),bytes=n,sha256=expected[rel],reused=rel in matches))
context=[]
for p in (T/'source/original').rglob('*'):
 if not p.is_file() or p.name.endswith('.tar.gz'):continue
 rel=str(p.relative_to(T/'source/original'))
 context.append(dict(path=rel,sha256=sha(p),source_clean000_sha256=expected.get(rel),matches_clean000=sha(p)==expected.get(rel) if rel in expected else None))
report=dict(records=records,verified=True,downloaded_bytes=sum(sizes[p] for p in missing),reused_bytes=sum(sizes[p] for p in matches),local_size_matched_files_hashed=tested,scan_wall_s=scan_s,total_wall_s=time.monotonic()-start,context=context,source_binding='current NAS clean/episode000/executed_source_sha256.json')
(T/'reports/original_asset_migration.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('records','context')},ensure_ascii=False))
