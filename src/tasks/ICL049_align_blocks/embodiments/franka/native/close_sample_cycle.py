"""Clean only this task's closed, remotely verified or diagnosed media."""
from pathlib import Path
import hashlib,json,os,shutil,time
T=Path(__file__).resolve().parents[1];receipt_path=T/'reports/nas_uploads/hard_episode000.json';proof=json.loads(receipt_path.read_text());p=Path(proof['local_path'])
assert p==T/'attempts/hard_episode000_sample03' and proof['status']=='verified' and proof['final_directory_sha256_reverified']
assert json.loads((T/'runtime/worker.json').read_text())['status']=='ready'
refs=[]
for q in Path('/proc/772644/fd').iterdir():
 try:
  s=os.readlink(q)
  if str(T/'attempts') in s:refs.append(s)
 except OSError:pass
assert not refs,refs
# Recheck all files once more immediately before clearing the sole local full episode.
for rel,item in proof['manifest'].items():
 f=p/rel;assert f.is_file() and f.stat().st_size==item['size'];assert hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256']
audit=T/'reports/sample_audit';audit.mkdir(exist_ok=True)
for name in ['result.json','validation.json','storage_validation.json','video_alignment.json','source_correspondence.json','scene_readback.json','hardware_dependency_readback.json','object_trace.jsonl','writers_closed.json']:
 shutil.copy2(p/name,audit/name)
shutil.copy2(p/'provenance/manifest.json',audit/'provenance_manifest.json')
released=sum(f.stat().st_size for f in p.rglob('*') if f.is_file());shutil.rmtree(p)
failed=T/'attempts/hard_episode000_sample01';removed=[]
assert json.loads((failed/'result.json').read_text())['status']=='failed'
assert json.loads((failed/'writers_closed.json').read_text())['all_managed_writers_closed']
assert (T/'reports/sample01_contact_diagnostic.jpg').exists() and (T/'reports/sample01_retry_reason.json').exists()
for f in list(failed.glob('*.mp4'))+list(failed.glob('*.parquet')):
 removed.append({'file':str(f.relative_to(T)),'bytes':f.stat().st_size});f.unlink()
cleanup={'completed':True,'time':time.time(),'full_success_attempt_removed':str(p),'success_bytes_released':released,'failed_media_removed':removed,'open_attempt_fds':refs,'retained_review':str(T/'reports/sample_review'),'review_reason':'Small head/front videos retained as the requested user sample; full episode exists on NAS only.'}
proof['local_cleanup']=cleanup;receipt_path.write_text(json.dumps(proof,indent=2))
(T/'reports/sample_cleanup.json').write_text(json.dumps(cleanup,indent=2))
print(json.dumps({'success_bytes_released':released,'failed_bytes_released':sum(x['bytes'] for x in removed),'preview_bytes':sum(f.stat().st_size for f in (T/'reports/sample_review').iterdir())},indent=2))
