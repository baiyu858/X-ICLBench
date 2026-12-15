"""Freeze per-source recorded appearance rather than inferring it from layout."""
import collections,hashlib,json,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 live=json.loads((T/'reports/resume_live_source_content_check.json').read_text());assert live['passed'] and live['files']==1200
 plan=json.loads((T/'plan.json').read_text());rows=[]
 for row in plan['rows']:
  source=T/'source/x5'/row['split']/row['source_name']
  if row['split']=='clean':
   metas=list(source.glob('episode_*.json'));assert len(metas)==1
   meta=metas[0];assert sha(meta)==row['source_files_sha256'][meta.name]
   raw=json.loads(meta.read_text());assert 'table_color_rgb' in raw and 'table_visual_override' in raw
   color=raw['table_color_rgb'];override=raw['table_visual_override']
   assert (color is None and override.get('applied') is False) or (color==override.get('color_rgb') and override.get('physics_modified') is False)
   material=T/'assets/shared/runtime_base/Material'/row['layout']['Table']['default'];mdls=list(material.glob('*.mdl'));assert len(mdls)==1
   appearance=dict(mode='native_material' if color is None else 'solid_color',color_rgb=color,source_metadata_path=row['source_episode']+'/'+meta.name,source_metadata_sha256=sha(meta),recorded_override=override,native_mdl=str(mdls[0].resolve()),native_mdl_sha256=sha(mdls[0]),table_geometry=row['layout']['Table'])
  else:
   appearance=dict(mode='source_usd',reference_scene=row['reference_scene'],reference_scene_sha256=row['reference_scene_sha256'],source_metadata_path=row['source_episode']+'/result.json',source_metadata_sha256=row['source_files_sha256']['result.json'],table_geometry=row['layout']['Table'])
  row['source_appearance']=appearance
  p=T/'inputs/franka'/row['split']/row['delivery_episode'];(p/'source_appearance.json').write_text(json.dumps(appearance,indent=2)+'\n')
  record=json.loads((p/'input_record.json').read_text());record['source_appearance']=appearance;(p/'input_record.json').write_text(json.dumps(record,indent=2)+'\n')
  rows.append(dict(source_episode=row['source_episode'],delivery_episode=row['split']+'/'+row['delivery_episode'],appearance=appearance))
 report=dict(time=time.time(),passed=True,formal_sources=len(rows),modes=dict(collections.Counter(r['appearance']['mode'] for r in rows)),rows=rows,prior_gap='clean source metadata table_visual_override was ignored and clean material binding was not independently validated',prior_pilot_status='user_rejected_for_strict_review; no human acceptance recorded')
 (T/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(T/'reports/strict_source_appearance_map_20261126.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
