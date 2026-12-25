"""Replace Hard clutter with the unified task pool; preserve clean layouts and quotas."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE),'/autodl-fs/data/ouziyi/workspace/robodojo','/autodl-fs/data/ouziyi/workspace/RoboDojo']
from franka_config import load_config,save_snapshot
from shared_runtime.distractor_assets import load_distractor_catalog
from shared_runtime.clutter_selection import clutter_config_for_episode
from icl001_shared_clutter import CATALOG,POOL,sample
from icl001_layout_policy import validate_layout

def main():
    source=HERE/'collection_plan_v2/plan.json';out=HERE/'collection_plan_v3';out.mkdir(exist_ok=True)
    common=load_config();save_snapshot(out,common)
    old=json.loads(source.read_text())
    if common['_sha256']!=old['franka_config_sha256']:raise ValueError('Shared config changed; regenerate base plan')
    config=clutter_config_for_episode(POOL,0)
    catalog=load_distractor_catalog(CATALOG);assets={a['id']:a for a in catalog['assets']};ids=list(config.distractor_asset_ids)
    rows=[]
    for row in old['entries']:
        row=dict(row);layout=json.loads(Path(row['layout']).read_text());split=row['split'];index=row['episode_id']
        path=out/'layouts'/split/f'episode_{index:03d}.json';path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            layout=json.loads(path.read_text());checks=validate_layout(layout,common)
        elif split=='hard':
            layout,checks=sample(layout,common,index,assets,ids)
            layout['icl001_layout']['extra_distractors']=[i['asset']['id'] for i in layout['icl001_layout']['shared_clutter']]
        else:checks=validate_layout(layout,common)
        if not path.exists():path.write_text(json.dumps(layout,indent=2)+'\n')
        path.with_suffix('.checks.json').write_text(json.dumps(checks,indent=2)+'\n')
        row.update(layout=str(path),layout_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),distractor_count=(9+index%3 if split=='hard' else 5),
            minimum_pair_gap_m=checks['minimum_pair_footprint_gap_m'],clutter_ids=[i['asset']['id'] for i in layout['icl001_layout'].get('shared_clutter',[])])
        if split=='hard':row['grapes_xyz_m']=None
        rows.append(row);print(f"[PLAN] {split}:{index:03d} objects={row['distractor_count']}",flush=True)
    plan={**old,'version':3,'entries':rows,'clutter_source':{'catalog':str(CATALOG),'catalog_sha256':catalog['sha256'],'pool':str(POOL),'physics':'visual_only_no_collision'},
          'hard_variations':['central scattered layout','unified T01 pool: 9..11 visual distractors','six balanced table styles','balanced red/green/blue/white lighting']}
    plan.pop('clutter_inventory',None)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with (out/'layout50.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(out/'plan.json',flush=True)
if __name__=='__main__':main()
