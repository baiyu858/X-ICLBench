"""Read both complete gzip/tar archives and verify shared asset contents."""
from pathlib import Path
import hashlib,json,sys
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'))
from finalize_hard_delivery import ssh
from run_franka import atomic

REMOTE=r'''
import hashlib,json,pathlib,sys,tarfile
x=json.load(sys.stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL049_align_blocks');records={}
for kind,item in x['archives'].items():
 p=root/item['name'];assert p.stat().st_size==item['bytes'];members={};total=0
 with tarfile.open(p,mode='r|gz') as archive:
  for m in archive:
   assert not m.issym() and not m.islnk(),m.name
   if not m.isfile():continue
   assert m.name not in members,m.name
   h=hashlib.sha256();size=0
   f=archive.extractfile(m)
   for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);size+=len(b)
   assert size==m.size,m.name
   members[m.name]={'sha256':h.hexdigest(),'bytes':size};total+=size
 if kind=='shared_assets':assert members==x['shared_files'],('shared file manifest differs',len(members),len(x['shared_files']))
 else:
  required=['code/batch_controller.py','configs/franka.yml','README.md','plan.json','reports/final_delivery_audit.json','docs/hard_delivery_retrospective.md']
  required += [f'inputs/franka/hard/episode{i:03d}/effective_scene.json' for i in range(75)]
  required += [f'source/x5/hard/episode{i:03d}/layout.json' for i in range(75)]
  assert all(a in members for a in required),[a for a in required if a not in members]
  assert not any('/clean/' in a or a.startswith('attempts/') for a in members)
 records[kind]={'passed':True,'file_count':len(members),'uncompressed_bytes':total,'all_file_contents_read':True,'shared_content_sha256_matched':kind=='shared_assets'}
print(json.dumps(records))
'''

def main():
 archives=json.loads((T/'reports/task_archive_uploads.json').read_text());expected={}
 def add(p,arc):
  p=Path(p);expected[arc]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 manifest=json.loads((T/'assets/shared/manifest.json').read_text());base=(T/'assets/shared/hard_clutter').resolve()
 for f in manifest['assets']:
  p=Path(f).resolve();add(p,'assets/unified/'+str(p.relative_to(base)))
 for p in (T/'assets/shared/objects').rglob('*'):
  if p.is_file():add(p,'assets/objects/'+str(p.relative_to(T/'assets/shared/objects')))
 for a in json.loads((T/'reports/environment_asset_verification.json').read_text())['checked']:
  add(a['local'],'assets/runtime_base/'+a['source'].removeprefix('Assets/'))
 add(T/'assets/shared/manifest.json','assets/manifest.json')
 proof=ssh(REMOTE,{'archives':archives,'shared_files':expected},3600)
 atomic(T/'reports/task_archive_content_validation.json',proof);print(json.dumps(proof,indent=2))
if __name__=='__main__':main()
