import json,hashlib,os,time,shutil,re,zipfile
from pathlib import Path
from pxr import UsdUtils,Sdf,Usd
R=Path(__file__).resolve().parent.parent;D=R/'assets/shared';D.mkdir(exist_ok=True)
P=Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared').resolve()
A=Path('/autodl-fs/data/ouziyi/Assets');C=Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors')
t=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((P/'manifest.json').read_text());reuse={x['source_path']:x for x in old['source_files']}
if not (D/'verified_common').exists():(D/'verified_common').symlink_to(P,target_is_directory=True)
checked=[]
for f in old['files']:
 p=P/f['path']
 if sha(p)!=f['sha256']:raise RuntimeError('Reused bundle changed '+str(p))
 checked.append({'path':str(p),'sha256':f['sha256'],'bytes':p.stat().st_size,'device':p.stat().st_dev,'inode':p.stat().st_ino,'links':p.stat().st_nlink})
roots={}
def add(p,role,expected=None):
 p=str(p);row=roots.setdefault(p,{'source':p,'roles':[],'expected_sha256':[]})
 if role not in row['roles']:row['roles'].append(role)
 if expected and expected not in row['expected_sha256']:row['expected_sha256'].append(expected)
for cat,idx,typ in [('test_tube',2,'Rigid'),('test_tube_slot',0,'Geometry')]:
 for name in ['object.usdz','metadata.json']:add(A/'Object/RoboDojo'/typ/cat/f'{idx:05d}'/name,'task_object')
for name in ['Simple_Room_nolight/simple_room_nolight.usd']:add(A/'Room'/name,'room')
add(A/'Background/brown_photostudio_02_4k.hdr','lighting','368251c254a47dc7aaf532a515c0bd9ad3708ce5a3c5bb520b1628bcb9a37bc0')
for row in old['root_assets']:
 if 'shared_hardware' in row['episodes']:add(row['source'],'shared_hardware',row['local_sha256'])
# The source hard configuration explicitly names this candidate pool. Every actual use is rechecked after inventory.
scene=json.loads((R/'source/x5/layouts/hard__episode000__hard_scene.json').read_text())
catalog=json.loads((R/'source/x5/distractor_catalog.json').read_text());items=catalog.get('assets',catalog.get('items',[]))
if isinstance(items,dict):items=list(items.values())
for row in items:
 if row['id'] in scene['config']['distractor_asset_ids']:
  add(C/row['path'],'hard_distractor',row.get('sha256'))
  for p,h in row.get('dependencies',{}).items():add(C/p,'hard_distractor_dependency',h)
# Actual source episodes are authoritative; later evaluation episodes use another pool.
for source in (R/'source/x5/layouts').glob('hard*__hard_scene.json'):
 hard=json.loads(source.read_text())
 for item in hard['distractors']:
  asset=item['asset'];add(asset['resolved_path'],'actual_hard_distractor',asset['sha256'])
  for ref,h in asset.get('dependencies',{}).items():add(Path(asset['catalog_directory'])/ref,'actual_hard_dependency',h)
# Ground and original table material are required during native scene construction.
for name in ['material_0122','material_0564']:
 for p in (A/'Material'/name).rglob('*'):
  if p.is_file():add(p,'native_material')
records={};missing=[];engine=[]
def prepare(p):
 p=Path(os.path.normpath(str(p)));key=str(p)
 if key in records:return records[key]['runtime_path']
 if not p.is_file():missing.append(key);return None
 h=sha(p)
 if key in reuse and h==reuse[key]['source_sha256']:
  o=reuse[key];dest=D/'verified_common'/o['runtime_path'];rel=str(dest.relative_to(D))
  records[key]={'source':key,'source_sha256':h,'runtime_path':rel,'runtime_sha256':sha(dest),'bytes':p.stat().st_size,'mode':'verified_existing_bundle'}
  return rel
 rel='new/'+hashlib.sha256(key.encode()).hexdigest()[:20]+p.suffix.lower();dest=D/rel;dest.parent.mkdir(exist_ok=True)
 records[key]={'source':key,'source_sha256':h,'runtime_path':rel,'bytes':p.stat().st_size,'mode':'local_reuse_no_download'}
 refs=[]
 if p.suffix.lower() in ['.usd','.usda','.usdc','.usdz']:
  a,b,c=UsdUtils.ExtractExternalReferences(str(p));refs=sorted(set(a+b+c))
 if p.suffix.lower()=='.mdl':refs=sorted(set(re.findall(r'texture_\w+\s*\(\s*"([^"\n]+)"',p.read_text(errors='replace'))))
 def mapped(ref):
  if not ref:return ref
  if ref in ['OmniPBR.mdl','OmniGlass.mdl','gltf/pbr.mdl']:engine.append(ref);return ref
  if '://' in ref:missing.append(ref);return ref
  q=Path(ref) if ref.startswith('/') else p.parent/ref
  r=prepare(q)
  return os.path.relpath(D/r,dest.parent) if r else ref
 remaps={ref:mapped(ref) for ref in refs}
 if p.suffix.lower() in ['.usd','.usda','.usdc']:
  src=Sdf.Layer.FindOrOpen(str(p));layer=Sdf.Layer.FindOrOpen(str(dest)) if dest.exists() else Sdf.Layer.CreateNew(str(dest));layer.TransferContent(src)
  UsdUtils.ModifyAssetPaths(layer,lambda ref:remaps.get(ref,ref));layer.Save()
 elif p.suffix.lower()=='.mdl':
  text=p.read_text()
  for ref,target in remaps.items():text=text.replace('"'+ref+'"','"'+target+'"')
  temp=dest.with_suffix('.mdl.tmp');temp.write_text(text);temp.replace(dest)
 elif not dest.exists():
  try:os.link(p,dest)
  except OSError:shutil.copyfile(p,dest)
 records[key]['authored_references']=refs;records[key]['runtime_sha256']=sha(dest)
 return rel
for p,row in roots.items():
 runtime=prepare(p)
 if runtime:
  row.update(runtime_path=runtime,local_sha256=records[p]['source_sha256'])
  if row['expected_sha256'] and not all(h==row['local_sha256'] for h in row['expected_sha256']):raise RuntimeError('Source hash mismatch '+p)
# Small native metadata lives in one task-owned directory; no individual symlink mapping.
for typ,cat,idx in [('Rigid','test_tube',2),('Geometry','test_tube_slot',0)]:
 dst=D/'native/Object/RoboDojo'/typ/cat/f'{idx:05d}';dst.mkdir(parents=True,exist_ok=True)
 for n in ['object.usdz','metadata.json']:
  src=D/records[str(A/'Object/RoboDojo'/typ/cat/f'{idx:05d}'/n)]['runtime_path'];target=dst/n
  if not target.exists():os.link(src,target)
report={'task':'ICL012_insert_tubes','root_assets':list(roots.values()),'files':list(records.values()),'reused_bundle_files':checked,'missing':sorted(set(missing)),'known_missing_reused_dependencies':old['known_missing_source_dependencies'],'engine_modules':sorted(set(engine)),'new_unique_bytes':sum(x['bytes'] for x in records.values() if x['mode']!='verified_existing_bundle'),'reused_logical_bytes':sum(x['bytes'] for x in checked),'downloaded_bytes':0,'elapsed_s':time.monotonic()-t,'inventory_complete':False}
(D/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['root_assets','files','reused_bundle_files']},indent=2))
