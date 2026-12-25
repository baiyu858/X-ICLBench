"""Content qualified local reuse only; never substitutes an asset by name."""
import json,hashlib,os,shutil,time
from pathlib import Path
T=Path(__file__).resolve().parents[1];B=T/'assets/shared'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
idx=json.loads((T/'reports/local_clutter_content_index.json').read_text());by={r['sha256']:Path(r['path']) for r in idx}
M=Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared');m=json.loads((M/'manifest.json').read_text())
for r in m['source_files']:by[r['source_sha256']]=M/r['raw_blob']
rows={};missing={};start=time.monotonic()
repairs=json.loads((T/'reports/authorized_repair_bundle.json').read_text())['models']
repairs.update(json.loads((T/'reports/authorized_paddle_bundle.json').read_text())['models'])
def reuse(src,dest,h):
 assert digest(src)==h,src;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert digest(dest)==h;return 'existing_verified'
 try:os.link(src,dest);return 'hardlink_verified'
 except OSError:shutil.copyfile(src,dest);return 'copy_verified'
for scene in sorted((T/'source/x5/hard').glob('*/hard_scene.json')):
 ep='hard/'+scene.parent.name;data=json.loads(scene.read_text())
 for item in data['distractors']:
  a=item['asset'];h=a['sha256'];src=by.get(h);dest=B/'clutter'/h/a['path']
  if src is None and a['id'] in ('headphones','eraser'):
   repair=json.loads((T/'reports/authorized_repair_bundle.json').read_text());replacement=Path(repair['models'][a['id']]);rh=digest(replacement)
   rows.setdefault(h,{'source_sha256':h,'runtime_path':str(replacement),'runtime_sha256':rh,'authorization':'user-selected full published repair bundle','episodes':[]})['episodes'].append(ep);continue
  if a['id'] in repairs:
   rp=Path(repairs[a['id']]);rh=digest(rp)
   rows.setdefault(h,{'source_sha256':h,'runtime_sha256':rh,'local':str(rp),'method':'user_authorized_published_repair_entire_directory','asset_id':a['id'],'episodes':[]})['episodes'].append(ep)
   continue
  if src is None:
   r=missing.setdefault(h,{'id':a['id'],'source_path':a.get('resolved_path'),'sha256':h,'episodes':[]});r['episodes'].append(ep);continue
  key=h+':'+a['path']
  if key not in rows:
   method=reuse(src,dest,h);deps=[]
   for ref,dh in a.get('dependencies',{}).items():
    dp=by.get(dh);relative=Path(ref)
    if '..' in relative.parts:raise RuntimeError('Dependency outside isolated asset directory: '+ref)
    if dp is None:missing.setdefault(dh,{'id':a['id']+'/'+ref,'sha256':dh,'episodes':[]})['episodes'].append(ep);continue
    target=B/'clutter'/h/relative;deps.append({'path':str(target),'sha256':dh,'method':reuse(dp,target,dh)})
   rows[key]={'id':a['id'],'source_path':a.get('resolved_path'),'source':str(src),'local':str(dest),'bytes':dest.stat().st_size,'sha256':h,'method':method,'dependencies':deps,'episodes':[]}
  rows[key]['episodes'].append(ep)
report={'scenes_checked':len(list((T/'source/x5/hard').glob('*/hard_scene.json'))),'expected_hard_scenes':74,'assets':list(rows.values()),'missing':list(missing.values()),'full_task_assets_complete':not missing,'elapsed_s':time.monotonic()-start,'new_asset_download_bytes':0}
(T/'reports/hard_assets_progress.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ('assets','missing')});print('qualified models',len(rows),'missing',[(r['id'],len(r['episodes'])) for r in missing.values()])
