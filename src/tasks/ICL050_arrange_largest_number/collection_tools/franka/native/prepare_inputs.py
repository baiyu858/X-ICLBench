import copy,gzip,json,hashlib,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=json.loads(gzip.open(T/'source/nas_snapshot.json.gz','rt').read());old=json.loads(Path('/autodl-fs/data/kangning/icl050_franka_x5_20261117/plan.json').read_text());by={r['path']:r for r in s['rows']};clean={r['source_episode']:r for r in old['rows']};mapping=[];existing={}
for r in s['rows']:
 if '/sim_franka/' not in r['path']:continue
 c=r['records'].get('source_correspondence.json');assert c,'Missing source mapping '+r['path']
 src=by[c['source_episode']];assert all(src['files'][n]['sha256']==h for n,h in c['source_files_sha256'].items()),r['path']
 assert c['source_episode'] not in existing,'Duplicate source'
 existing[c['source_episode']]=r['path']
rows=[]
for src in sorted((r for r in s['rows'] if '/sim/' in r['path']),key=lambda r:(r['split'],r['name'])):
 if src['split']=='clean':base=copy.deepcopy(clean[src['path']])
 else:
  ls=src['records']['layout_source.json'];cp='/nas/ouziyi/datasets/sim/ICL050_arrange_largest_number/clean/'+Path(ls['reference_episode']).name
  base=copy.deepcopy(clean[cp]);assert src['files']['layout.json']['sha256']==ls['layout_sha256'];assert src['records']['layout.json']==base['layout']
  base.update(split='hard',hard_scene=src['records']['hard_scene.json'])
 base.update(source_episode=src['path'],source_name=src['name'],source_files_sha256={n:x['sha256'] for n,x in src['files'].items()},source_result=src['records']['result.json'],layout=src['records']['layout.json'],source_duration_s=src['duration_s'],duration_limit_s=src['limit_s'],source_head_video=src['path']+'/video.mp4',case_id=len(rows))
 base['episode_id']=next(i for i,r in enumerate(old['rows']) if r['source_episode']==src['path']) if src['split']=='clean' else int(src['name'].replace('episode',''))
 base['output_relpath']=base['split']+'/episode%03d'%base['episode_id']
 for label,p in base['assets'].items():assert sha(p)==base['asset_sha256'][label]
 rows.append(base);mapping.append(dict(source_path=src['path'],source_name=src['name'],source_duration_s=src['duration_s'],duration_limit_s=src['limit_s'],output_relpath=base['output_relpath'],existing_delivery=existing.get(src['path']),status='reused_existing_source_bound' if src['path'] in existing else 'missing'))
(T/'inputs/source_bound_plan.json').write_text(json.dumps({'task':'ICL050_arrange_largest_number','native_task':'arrange_largest_number','rows':rows,'franka_config_sha256':sha(T/'configs/franka.yml')},indent=2))
(T/'reports/source_output_mapping.json').write_text(json.dumps(mapping,indent=2));(T/'reports/existing_reuse.json').write_text(json.dumps({'reused_clean':len(existing),'reused_hard':0,'missing':[r for r in mapping if r['status']=='missing'],'verification':'all existing source_correspondence hashes match current NAS source'},indent=2))
print(json.dumps({'prepared':len(rows),'existing_source_bound':len(existing),'missing':len(mapping)-len(existing),'pilot':next(r['path'] for r in s['rows'] if '/sim/' in r['path'] and r['split']=='hard')}))
