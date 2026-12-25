"""Read-only full-byte revalidation, bounded SFTP chunks, no local asset copies."""
import sys,json,time,hashlib,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from nas_sim_readonly import ReadOnlySFTP
from nas_batch import batch,checked_paths,string,u32
T=Path(__file__).resolve().parents[1]
def main():
 source=T/'source/x5';jobs=[]
 for p in source.glob('*/*/*'):
  if p.is_file() and p.name!='listing.json':jobs.append((p,'/nas/ouziyi/datasets/sim/ICL003_stack_blocks_three/'+str(p.relative_to(source))))
 start=time.monotonic();results=[]
 with ReadOnlySFTP(root='/') as c:
  for off in range(0,len(jobs),24):
   group=jobs[off:off+24];paths=checked_paths(c,[r for p,r in group]);handles=[]
   for (local,remote),(kind,p) in zip(group,batch(c,[(17,string(x)) for x in paths])):
    assert kind==105 and p.attrs()['size']==local.stat().st_size,remote
   for kind,p in batch(c,[(3,string(x)+u32(1)+u32(0)) for x in paths]):
    assert kind==102;handles.append(p.string())
   reads=[];ranges=[];hashes=[hashlib.sha256() for _ in group]
   for i,((local,remote),handle) in enumerate(zip(group,handles)):
    for pos in range(0,local.stat().st_size,131072):
     n=min(131072,local.stat().st_size-pos);ranges.append((i,n));reads.append((5,string(handle)+struct.pack('>Q',pos)+u32(n)))
   for (i,n),(kind,p) in zip(ranges,batch(c,reads)):
    assert kind==103;raw=p.string();assert len(raw)==n;hashes[i].update(raw)
   for (local,remote),h in zip(group,hashes):
    actual=h.hexdigest();assert actual==hashlib.sha256(local.read_bytes()).hexdigest(),remote
    results.append(dict(remote=remote,bytes=local.stat().st_size,sha256=actual))
   for kind,p in batch(c,[(4,string(h)) for h in handles]):assert kind==101 and p.number()==0
 proof=dict(passed=True,time=time.time(),files=len(results),elapsed_s=time.monotonic()-start,results=results)
 (T/'reports/resume_live_source_content_check.json').write_text(json.dumps(proof,indent=2));print({k:v for k,v in proof.items() if k!='results'})
if __name__=='__main__':main()
