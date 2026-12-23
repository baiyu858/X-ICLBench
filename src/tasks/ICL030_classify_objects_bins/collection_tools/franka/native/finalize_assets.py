import json,hashlib,time
from pathlib import Path
from pxr import UsdUtils
B=Path(__file__).resolve().parents[1];summary=json.loads((B/'reports/source_inventory_summary.json').read_text());assert summary['complete'] and summary['episodes']==150
hard=json.loads((B/'reports/hard_assets_resolution.json').read_text());assert hard['status']=='complete',hard['missing']
overrides=json.loads((B/'reports/override_localization.json').read_text());assert overrides['status']=='complete' and len(overrides['files'])==75,overrides.get('missing')
core=json.loads((B/'reports/core_usd_localization.json').read_text());assert core['passed'];base=json.loads((B/'reports/base_asset_migration.json').read_text());rows=core['files']+base['files']+hard['files'];audit=[]
for r in rows:
 p=Path(r['local']);assert p.is_file();assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],p
for r in hard['files']:
 p=Path(r['local'])
 if p.suffix not in ['.usd','.usda','.usdc','.usdz']:continue
 layers,assets,missing=UsdUtils.ComputeAllDependencies(str(p));audit.append({'root':str(p),'missing':list(missing),'layer_count':len(layers),'asset_count':len(assets)})
assert not any(r['missing'] for r in audit),[r for r in audit if r['missing']]
textures=[]
for p in (B/'assets/shared/table_textures').glob('*.png'):
 h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==p.stem;textures.append({'local':str(p),'sha256':h,'bytes':p.stat().st_size,'method':'source_episode_texture_sha256_verified'})
rows+=textures
manifest={'status':'verified_complete','task':'ICL030_classify_objects_bins','source_episodes':150,'time':time.time(),'files':rows,'unique_content_bytes':sum({r['sha256']:r['bytes'] for r in rows}.values()),'hard_usd_dependency_audit':audit,'episode_override_localization':str(B/'reports/override_localization.json'),'core_localization':core,'source_inventory':str(B/'reports/source_inventory_summary.json'),'hardware_reuse':'canonical Franka and camera/stand from config; source table overrides preserved','not_a_physical_success_receipt':True}
(B/'assets/shared/manifest.json').write_text(json.dumps(manifest,indent=2));print('ASSETS_VERIFIED_COMPLETE',len(rows),manifest['unique_content_bytes'])
