"""Retain measured failure evidence, then defer only a failed physical layout."""
from pathlib import Path
import hashlib,io,json,os,shutil,tarfile,time

B=Path(__file__).resolve().parents[1]

def defer_capture(attempt,reason):
 attempt=Path(attempt).resolve()
 assert attempt.parent==B/'attempts' and not (B/'runtime/POISONED').exists()
 heartbeat=json.loads((B/'runtime/heartbeat.json').read_text())
 assert not heartbeat['capture'] and Path(heartbeat['attempt']).resolve()==attempt
 result=json.loads((attempt/'result.json').read_text())
 assert not result.get('accepted')
 validation=attempt/'validation.json'
 if validation.exists():
  checks=json.loads(validation.read_text())['checks']
  failed=[name for name,passed in checks.items() if not passed]
  assert failed and all(name.startswith('pair') and any(key in name for key in ('_xy_','_axis_','_depth_','_stable_')) for name in failed),failed
 else:
  from defer_motion import HINTS
  assert any(hint in str(reason) for hint in HINTS)
 for plan in (B/'inputs/franka').glob('*/*/replay_plan.json'):
  assert Path(json.loads(plan.read_text())['baseline']).resolve()!=attempt
 assert not any(p.is_symlink() for p in attempt.rglob('*'))
 payload={str(p.relative_to(attempt)):p.read_bytes() for p in attempt.rglob('*') if p.is_file() and p.suffix!='.mp4' and p.name!='depth.parquet'}
 assert all(name in payload for name in ('result.json','task_trace.jsonl','effective_scene.json','code_sha256.json'))
 manifest={name:hashlib.sha256(raw).hexdigest() for name,raw in payload.items()}
 archive=B/'reports/deferred_evidence'/(attempt.name+'_capture.tar.gz')
 assert not archive.exists()
 with tarfile.open(archive,'w:gz') as tar:
  for name,raw in payload.items():
   info=tarfile.TarInfo('capture/'+name);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
 with tarfile.open(archive) as tar:
  assert {m.name.removeprefix('capture/'):hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar if m.isfile()}==manifest
 entry={'first_delivery':result['delivery_relative'],'source_episode':result['source_episode'],'reason':str(reason),'status':'deferred_capture_physical_recovery_required','evidence':str(archive),'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'manifest':manifest,'time':time.time(),'success_counted':False,'bulk_media_cleanup_after_diagnosis':True}
 index_path=B/'reports/deferred_motion.json';index=json.loads(index_path.read_text());sha=result['source_layout_sha256']
 assert sha not in index['by_layout_sha256'],'Preserve existing deferral before replacing evidence'
 index['by_layout_sha256'][sha]=entry
 temporary=index_path.with_suffix('.capture.tmp');temporary.write_text(json.dumps(index,indent=2));os.replace(temporary,index_path)
 # Archive has been checked byte-for-byte; measured actions and traces remain.
 shutil.rmtree(attempt)
 return entry
