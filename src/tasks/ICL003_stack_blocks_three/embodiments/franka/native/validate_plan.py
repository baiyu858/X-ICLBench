"""Independent checks for frozen clean/hard quotas, diversity and clutter safety."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),'/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo','/data0/ouziyi/workspace/RoboDojo']
from franka_config import load_task_bundle
from icl003_layout_policy import validate_layout,effective_layout
from shared_runtime.distractor_assets import load_distractor_catalog

def validate(path):
 path=Path(path);plan=json.loads(path.read_text());common=load_task_bundle()['common']
 assert plan['franka_config_sha256']==common['_sha256']
 if plan.get('recording_protocol'):
  import yaml
  motion=HERE/'configs/motion.yml'
  assert hashlib.sha256(motion.read_bytes()).hexdigest()==plan['motion_config_sha256']
  assert plan['recording_protocol']['physics_dt_s']==yaml.safe_load(motion.read_text())['physics_dt_s']==.004
 assert Counter(r['split'] for r in plan['entries'])=={'clean':25,'hard':25}
 catalog=load_distractor_catalog(plan['clutter_catalog']);assert catalog['sha256']==plan['catalog_sha256']
 assert hashlib.sha256(Path(plan['clutter_pool']).read_bytes()).hexdigest()==plan['pool_sha256']
 assets={a['id']:a for a in catalog['assets']};positions=set();usage=Counter();lighting=Counter();styles=Counter();gaps=[]
 for row in plan['entries']:
  source=Path(row['layout']);assert hashlib.sha256(source.read_bytes()).hexdigest()==row['layout_sha256']
  layout=json.loads(source.read_text());effective=effective_layout(layout,common)
  assert effective['Rigid']==layout['Rigid'], 'Native replay changes frozen positions'
  checks=validate_layout(effective,common);gaps.append(checks['minimum_pair_footprint_gap_m'])
  blocks=layout['Rigid']['block'];assert len(blocks)==3 and {b['label'] for b in blocks}=={'block_0','block_1','block_2'}
  xyz=tuple(tuple(b['default_pos']) for b in blocks);assert xyz not in positions;positions.add(xyz)
  clutter=layout['icl003_layout'].get('shared_clutter',[])
  if row['split']=='clean':assert not clutter
  else:
   assert 9<=len(clutter)<=11
   ids=[i['asset']['id'] for i in clutter];assert len(ids)==len(set(ids));usage.update(ids)
   for item in clutter:assert item['asset']==assets[item['asset']['id']] and item['physics']=='visual_only'
   appearance=layout['icl003_layout']['appearance'];lighting[appearance['light_color']]+=1;styles[appearance['table_style']]+=1
 assert len(positions)==50 and len(usage)==15 and len(styles)==6 and len(lighting)==4
 report={'passed':True,'quotas':{'clean':25,'hard':25},'distinct_block_layouts':len(positions),'clutter_pool_models_used':len(usage),'clutter_usage':dict(usage),'hard_counts':dict(Counter(r['clutter_count'] for r in plan['entries'] if r['split']=='hard')),'table_styles':dict(styles),'lighting':dict(lighting),'minimum_pair_gap_m':min(gaps),'scope':'CPU bounds/frustum/hash/quota/diversity checks; GPU reachability, image occlusion and physics pending','collection_started':False}
 (path.parent/'validation.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':print(json.dumps(validate(sys.argv[1]),indent=2))
