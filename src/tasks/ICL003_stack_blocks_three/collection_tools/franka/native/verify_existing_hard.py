"""Read-only streamed SHA verification, without downloading episode media to disk."""
import json,hashlib,time,struct
from pathlib import Path
from nas_sim_readonly import ReadOnlySFTP,string,u32
from nas_batch import batch,checked_paths
T=Path(__file__).resolve().parents[1];H=Path('/root/ljx-f/sim_migration_20261123/handoff_originals/extracted/root/autodl-tmp/ljx-f/fs_mirror/official/ICL003_stack_blocks_three')
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
rows=json.loads((T/'reports/current_existing_delivery_audit.json').read_text())['rows'];start=time.monotonic();proofs=[]
with ReadOnlySFTP(root='/') as c:
 for row in rows:
  if row['split']!='hard' or row['status']!='reuse_candidate':continue
  old=json.loads((H/'reports/nas_uploads'/('hard_'+row['delivery_episode']+'.json')).read_text());assert old['full_SHA256_after_publication'] and old['source_episode']==row['source_episode'];assert abs(old['source_duration_s']-row['source_duration_s'])<1e-6
  items=list(old['manifest'].items());paths=checked_paths(c,[old['nas_path']+'/'+n for n,m in items]);results=[]
  for (name,meta),path in zip(items,paths):
   kind,p=c.request(17,string(path));assert kind==105;assert p.attrs()['size']==meta['size']
   kind,p=c.request(3,string(path)+u32(1)+u32(0));assert kind==102;handle=p.string();h=hashlib.sha256();length=meta['size']
   try:
    for base in range(0,length,32*131072):
     ranges=[(off,min(131072,length-off)) for off in range(base,min(length,base+32*131072),131072)]
     for (off,n),(kind,p) in zip(ranges,batch(c,[(5,string(handle)+struct.pack('>Q',off)+u32(n)) for off,n in ranges])):
      assert kind==103;data=p.string();assert len(data)==n;h.update(data)
   finally:c.close(handle)
   actual=h.hexdigest();assert actual==meta['sha256'],(path,actual,meta['sha256']);results.append(dict(path=path,size=length,sha256=actual))
  report=dict(passed=True,source_episode=row['source_episode'],nas_path=old['nas_path'],time=time.time(),all_file_SHA256_matches_prior_verified_delivery=True,manifest_id=old['manifest_id'],file_count=len(results),bytes=sum(r['size'] for r in results),files=results,duration_limit_s=row['duration_limit_s'],duration_s=old['duration_s'],method='read_only_SFTP_streamed_full_file_SHA256_no_local_media',elapsed_s=time.monotonic()-start)
  save(T/'reports/reused_hard'/('hard_'+row['delivery_episode']+'.json'),report);proofs.append(report);save(T/'reports/verified_existing_hard_index.json',dict(time=time.time(),verified=len(proofs),target=16,episodes=[{k:v for k,v in p.items() if k!='files'} for p in proofs]));print(json.dumps({k:v for k,v in report.items() if k!='files'}),flush=True)
