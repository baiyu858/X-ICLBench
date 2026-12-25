"""Keep an accepted long diagnostic recoverable without stopping ready sources."""
from pathlib import Path
import hashlib,json,os,tarfile,time

B=Path(__file__).resolve().parents[1]

def defer_duration(rel):
 effective=json.loads((B/'inputs/franka'/rel/'effective_scene.json').read_text())
 plan_path=B/'inputs/franka'/rel/'replay_plan.json';plan=json.loads(plan_path.read_text())
 qualification=Path(plan['baseline']).resolve()
 assert qualification.is_relative_to(B/'runtime/qualification') and plan['reference_kind']=='diagnostic'
 result=json.loads((qualification/'result.json').read_text())
 assert result['accepted'] and result['qualification_only'] and plan['frames']>2400
 assert result['source_layout_sha256']==effective['original_layout_sha256']==plan['source_layout_sha256']
 archive=B/'reports/deferred_evidence'/(rel.replace('/','_')+'_qualified_duration_'+str(time.time_ns())+'.tar.gz')
 with tarfile.open(archive,'w:gz') as tar:
  tar.add(qualification,arcname='qualification');tar.add(plan_path,arcname='replay_plan.json')
 with tarfile.open(archive) as tar:
  for name in ('qualification/result.json','qualification/effective_scene.json','replay_plan.json'):
   expected=plan_path if name=='replay_plan.json' else qualification/name.split('/')[-1]
   assert tar.extractfile(name).read()==expected.read_bytes()
 path=B/'reports/deferred_motion.json';index=json.loads(path.read_text());sha=effective['original_layout_sha256']
 assert sha not in index['by_layout_sha256']
 entry={'first_delivery':rel,'source_episode':effective['source_episode'],'reason':f'Accepted diagnostic needs motion retiming: {result["frames"]}diagnostic frames; {plan["frames"]}planned formal frames exceed2400. Keep physical acceptance unchanged; continue other ready sources.','status':'qualified_duration_recovery_required','evidence':str(archive),'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'accepted_qualification_preserved':str(qualification),'time':time.time(),'success_counted':False}
 index['by_layout_sha256'][sha]=entry;temporary=path.with_suffix('.duration.tmp');temporary.write_text(json.dumps(index,indent=2));os.replace(temporary,path)
 return entry
