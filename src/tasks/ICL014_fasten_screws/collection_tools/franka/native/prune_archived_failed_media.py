"""Retain diagnosed failure trajectories/provenance; discard redundant bulk media."""
from pathlib import Path
import tarfile,json,hashlib,os,time
B=Path(__file__).resolve().parents[1];rows=[]
for archive in sorted((B/'reports/archived_attempts').glob('*.tar.gz')):
 oldmanifest=json.loads(archive.with_name(archive.name.removesuffix('.tar.gz')+'.manifest.json').read_text());expected={};removed=[];tmp=archive.with_suffix('.partial');before=archive.stat().st_size
 with tarfile.open(archive,'r:gz') as src,tarfile.open(tmp,'w:gz') as dst:
  for m in src:
   rel=str(Path(m.name).relative_to(archive.name.removesuffix('.tar.gz')))
   if m.isfile() and (m.name.endswith('.mp4') or Path(m.name).name=='depth.parquet'):removed.append(rel);continue
   if m.isfile():
    data=src.extractfile(m).read();assert hashlib.sha256(data).hexdigest()==oldmanifest[rel];expected[rel]=oldmanifest[rel]
    import io
    dst.addfile(m,io.BytesIO(data))
   else:dst.addfile(m)
 with tarfile.open(tmp) as t:
  actual={str(Path(m.name).relative_to(archive.name.removesuffix('.tar.gz'))):hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile()}
 assert actual==expected;os.replace(tmp,archive);archive.with_name(archive.name.removesuffix('.tar.gz')+'.manifest.json').write_text(json.dumps(expected,indent=2));rows.append({'archive':str(archive),'removed_media':removed,'released_bytes':before-archive.stat().st_size,'remaining_evidence_sha256_verified':True})
(B/'reports/failed_media_cleanup.json').write_text(json.dumps({'time':time.time(),'diagnosis':'Existing failure result, source/code hashes, measured joint/action and task traces retained; native crash report retained separately','records':rows},indent=2));print('released_bytes',sum(r['released_bytes'] for r in rows))
