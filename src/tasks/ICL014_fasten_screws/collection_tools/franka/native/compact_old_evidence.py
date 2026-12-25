from pathlib import Path
import json,tarfile,hashlib,shutil,os,time
B=Path(__file__).resolve().parents[1];protected={str(Path(json.loads(p.read_text())['baseline']).resolve()) for p in (B/'inputs/franka').glob('*/*/replay_plan.json')}
archive=B/'reports/archived_attempts';archive.mkdir(exist_ok=True)
records=[]
for p in sorted((B/'attempts').iterdir()):
 if str(p.resolve()) in protected or not (p/'result.json').is_file():continue
 result=json.loads((p/'result.json').read_text())
 if not result.get('status','').startswith('failed') and p.name!='clean_episode000_20261119T124612':continue
 assert not any(q.is_symlink() for q in p.rglob('*'))
 if result.get('accepted'):assert json.loads((B/'reports/nas_uploads/clean_episode000.json').read_text())['post_publish_full_sha256']
 files={str(q.relative_to(p)):hashlib.sha256(q.read_bytes()).hexdigest() for q in p.rglob('*') if q.is_file()};before=sum(q.stat().st_blocks*512 for q in p.rglob('*') if q.is_file())
 dest=archive/(p.name+'.tar.gz')
 with tarfile.open(dest,'w:gz') as t:t.add(p,arcname=p.name)
 with tarfile.open(dest,'r:gz') as t:
  actual={str(Path(m.name).relative_to(p.name)):hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t.getmembers() if m.isfile()}
 assert actual==files
 (archive/(p.name+'.manifest.json')).write_text(json.dumps(files,indent=2));shutil.rmtree(p);records.append({'attempt':p.name,'original_allocated_bytes':before,'archive_bytes':dest.stat().st_size,'files':len(files),'sha256_reverified':True})
(B/'reports/evidence_compaction.json').write_text(json.dumps({'time':time.time(),'records':records},indent=2));print(json.dumps(records,indent=2))
