"""Preserve complete small qualification evidence; defer motion-only failures."""
from pathlib import Path
import json,time,hashlib,tarfile,io,os,shutil
B=Path(__file__).resolve().parents[1]
HINTS=('Planning failed','No collision-checked','No continuous local','Physical grasp did not lift','Nut slipped','Nut tilted','Released pair failed','Thread contact lost','Nut/bolt thread-entry alignment exceeded','Insufficient verified rotation','Complete-episode physical clock limit','Tracking error')
def index():
 p=B/'reports/deferred_motion.json';return json.loads(p.read_text()) if p.exists() else {'by_layout_sha256':{}}
def defer(rel,error):
 assert any(h in str(error) for h in HINTS)
 assert not (B/'runtime/POISONED').exists()
 effective_path=B/'inputs/franka'/rel/'effective_scene.json';effective=json.loads(effective_path.read_text());q=B/'runtime/qualification'/rel;result=json.loads((q/'result.json').read_text());assert not result.get('accepted')
 out=B/'reports/deferred_evidence';out.mkdir(exist_ok=True);archive=out/(rel.replace('/','_')+'_'+time.strftime('%Y%m%dT%H%M%S')+'.tar.gz');payload={'effective_scene.json':effective_path.read_bytes(),'franka.yml':(B/'configs/franka.yml').read_bytes()}
 for p in q.rglob('*'):
  if p.is_file():payload['qualification/'+str(p.relative_to(q))]=p.read_bytes()
 for p in (B/'code').glob('*.py'):payload['code/'+p.name]=p.read_bytes()
 manifest={name:hashlib.sha256(raw).hexdigest() for name,raw in payload.items()}
 with tarfile.open(archive,'w:gz') as tar:
  for name,raw in payload.items():info=tarfile.TarInfo(name);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
 with tarfile.open(archive) as tar:assert {m.name:hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar if m.isfile()}==manifest
 d=index();d['by_layout_sha256'][effective['original_layout_sha256']]={'first_delivery':rel,'source_episode':effective['source_episode'],'reason':str(error),'status':'deferred_motion_recovery_required','evidence':str(archive),'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'manifest':manifest,'time':time.time(),'success_counted':False};p=B/'reports/deferred_motion.json';tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
 shutil.rmtree(q)
 return d
