import sys,json,pathlib,time,hashlib,collections,os,signal
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
B=pathlib.Path(__file__).resolve().parents[1]; T='ICL014_fasten_screws';ROOT='/nas/ouziyi/datasets/sim/'+T
signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('preparation exceeded 3600 seconds')));signal.alarm(3600)
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(b):return hashlib.sha256(b).hexdigest()
audit=pathlib.Path('/root/autodl-tmp/ljx-f/resource_audit_011_014');prior=json.loads((audit/'full_layouts.json').read_text())['tasks'][T]
report={'started':time.time(),'episodes':[],'downloads':[],'missing':[],'source_root':ROOT,'connection_count':1}
with ReadOnlySFTP(root='/',connect_timeout=30) as s:
 for split in ['clean','hard']:
  eps=[e['name'] for e in s.list(ROOT+'/'+split,200)['entries'] if e.get('directory') and not e['name'].startswith('.')]
  assert len(eps)==75,(split,len(eps))
  for i,ep in enumerate(sorted(eps)):
   rel=split+'/'+ep;dst=B/'source/x5'/rel;dst.mkdir(parents=True,exist_ok=True)
   entries=s.list(ROOT+'/'+rel,100)['entries'];save(dst/'directory_inventory.json',entries)
   records=[]
   for e in entries:
    n=e['name']
    if e.get('directory') or not (n.endswith(('.json','.yml','.yaml','.usda','.mdl','.png','.jpg')) or n=='instruction.txt'):continue
    if n in ['arm_assignments.json']:continue
    p=dst/n
    if p.exists():raw=p.read_bytes();status='reused'
    else:
     s.download(ROOT+'/'+rel+'/'+n, max(e['size']+1,1024),str(p),read_requests=32,read_chunk_size=131072);raw=p.read_bytes();assert len(raw)==e['size'];status='downloaded'
    records.append({'name':n,'bytes':len(raw),'sha256':sha(raw),'status':status})
   report['episodes'].append({'source':rel,'delivery':split+f'/episode{i:03d}','files':records})
   if i%15==0:print('SOURCE',split,i,flush=True)
   save(B/'reports/source_preparation.json',report)
 # Get source implementation provenance and task scripts without starting any remote process.
 candidates=['/nas/ouziyi/robodojo/task_packages/T14_fasten_screws','/nas/ouziyi/workspace/robodojo/task_packages/T14_fasten_screws','/nas/ouziyi/RoboDojo/task/RoboDojo/tasks/fasten_screws.py']
 for p in candidates:
  try:report.setdefault('implementation_probe',{})[p]=s.list(p,80)
  except Exception as e:report.setdefault('implementation_probe',{})[p]={'error':str(e)}
 report['finished']=time.time();save(B/'reports/source_preparation.json',report)
print('SOURCE_COMPLETE',len(report['episodes']),time.time()-report['started'],flush=True)
