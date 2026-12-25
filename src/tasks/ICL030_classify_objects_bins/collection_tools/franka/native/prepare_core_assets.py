import json,hashlib,time,os,shutil
from pathlib import Path
from nas_read import NASRead
B=Path(__file__).resolve().parents[1];E=B/'source/pilot_reference/executed/executed_sources';D=B/'assets/shared';m=json.loads((E/'assets/asset_manifest.json').read_text());actual_runtime=json.loads((B/'source/pilot_reference/runtime_asset_sha256.json').read_text());rows=[];missing=[];start=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with NASRead('/') as c:
 for a in m['assets']:
  if a['category'] not in ['basket','figurine','pen','watch']:continue
  source=a['source'];h=a['source_sha256'];rel=source.split('/Assets/')[1];dest=D/'Assets'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():assert sha(dest)==h;method='already_verified_local'
  else:
   local=Path('/autodl-fs/data/ouziyi/Assets')/rel
   if local.exists() and sha(local)==h:shutil.copy2(local,dest);method='verified_local_reuse'
   else:
    try:
     s=c.request(17,__import__('nas_sim_readonly').string(c.scoped_path(source)))[1].attrs();size=s['size']
     print('DOWNLOAD',rel,size,flush=True)
     rec=c.download(source,size+1,str(dest),expected_sha256=h,read_chunk_size=131072);method='nas_download';(dest.parent/'download_receipt.json').write_text(json.dumps(rec,indent=2))
    except OSError as e:
     missing.append({'remote':source,'used_by':'all clean/hard ICL030 episodes','sha256':h,'error':str(e)});(B/'reports/missing_assets.json').write_text(json.dumps(missing,indent=2));print('MISSING',source,flush=True);continue
  wrapper=E/a['usd'];assert sha(wrapper)==actual_runtime[a['usd']];wd=D/'wrappers'/Path(a['usd']).relative_to('assets');wd.parent.mkdir(parents=True,exist_ok=True)
  for p in wrapper.parent.iterdir():
   q=wd.parent/p.name
   if p.is_file() and not q.exists():shutil.copy2(p,q)
  rows.append({'remote':source,'local':str(dest),'sha256':h,'bytes':dest.stat().st_size,'method':method,'source_wrapper':str(wrapper),'runtime_wrapper':str(wd),'wrapper_source_sha256':actual_runtime[a['usd']],'builder_manifest_wrapper_sha256':a['usd_sha256']})
  (B/'reports/core_asset_migration.json').write_text(json.dumps({'files':rows,'missing':missing,'bytes':sum(x['bytes'] for x in rows),'elapsed_s':time.monotonic()-start,'status':'core_models_only'},indent=2))
print('CORE_COMPLETE',len(rows),'missing',len(missing),flush=True)
