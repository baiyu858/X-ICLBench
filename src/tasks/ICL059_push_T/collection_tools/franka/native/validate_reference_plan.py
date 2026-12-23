"""Recheck all frozen layouts, source hashes, split contracts and visibility."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE),'/autodl-fs/data/ouziyi/workspace/robodojo','/autodl-fs/data/ouziyi/workspace/RoboDojo']
from franka_config import load_config
from icl059_layout_policy import validate_layout,all_objects

def validate(plan_path):
    plan=json.loads(plan_path.read_text());common=load_config(plan_path.parent/'franka_config_input.yml')
    assert common['_sha256']==plan['franka_config_sha256']
    counts=plan.get('counts',{'clean':25,'hard':25})
    assert len(plan['entries'])==sum(counts.values())
    summary={};seen=set();catalogs={}
    assert plan['version']==20
    sources=json.loads((HERE/'reference_layout_audit_20261111/source_layouts_full.json').read_text())
    for split in ('clean','hard'):
        rows=[row for row in plan['entries'] if row['split']==split]
        assert sorted(row['episode_id'] for row in rows)==list(range(counts[split]))
        for row in rows:
            p=Path(row['layout']);assert hashlib.sha256(p.read_bytes()).hexdigest()==row['layout_sha256']
            layout=json.loads(p.read_text());assert layout['icl059_layout']['coordinate_frame']=='world'
            objects=all_objects(layout);shared=layout['icl059_layout'].get('shared_clutter',[])
            assert len(objects)==(7 if split=='clean' else (2 if shared else 13))
            if shared:
                assert 9<=len(shared)<=11
                assert len({item['asset']['id'] for item in shared})==len(shared)
                from shared_runtime.distractor_assets import load_distractor_catalog
                catalog_path=layout['icl059_layout']['shared_clutter_catalog']['path']
                if catalog_path not in catalogs:
                    catalogs[catalog_path]={a['id']:a for a in load_distractor_catalog(catalog_path)['assets']}
                assert all(item['asset']==catalogs[catalog_path][item['asset']['id']] for item in shared)
            assert len(objects['target']['scale'])==3
            appearance=layout['icl059_layout']['appearance']
            assert (appearance['table_style']=='clean')==(split=='clean')
            xyz=tuple(objects['target']['default_pos'][:2])
            if split=='hard':
                assert xyz not in seen;seen.add(xyz)
            else:
                # The supplied reference contains repeated target positions.
                # Preserve them instead of inventing jitter for uniqueness.
                source=sources[row['episode_id']]
                assert row['source_layout']==source['path']
                assert row['source_layout_sha256']==source['sha256']
                original=all_objects(source['layout'])
                adjustment=layout['icl059_layout'].get('adjustment')
                changes={c['label']:c for c in adjustment['changes']} if adjustment else {}
                assert set(objects)==set(original)
                for label,obj in objects.items():
                    src=original[label]
                    for field in ('category','category_idx','default_ori','scale','visual','physics'):
                        assert obj.get(field)==src.get(field),(row['episode_id'],label,field)
                    if label in changes:
                        assert changes[label]['original_xyz']==src['default_pos']
                        assert changes[label]['adjusted_xyz']==obj['default_pos']
                        assert obj['default_pos'][2]==src['default_pos'][2]
                    else:assert obj['default_pos']==src['default_pos']
            validate_layout(layout,common)
        summary[split]={'count':len(rows),'all_static_geometry_passed':True,
                        'table_styles':dict(Counter(row['table_style'] for row in rows)),
                        'light_colors':dict(Counter(row['light_color'] for row in rows))}
    if plan.get('version',0)>=15:
        policy=plan['collection_policy']
        for split in ('clean','hard'):
            assert Counter(summary[split]['light_colors'])==Counter(policy['lighting_counts'][split])
        assert summary['hard']['table_styles']=={k:sum(v.values()) for k,v in plan['cloth_light_coverage'].items()}
        for style,expected in plan['cloth_light_coverage'].items():
            assert dict(Counter(r['light_color'] for r in plan['entries'] if r['split']=='hard' and r['table_style']==style))==expected
    report={'passed':True,'scope':'CPU geometry/hashes/contracts only; GPU acceptance recorded separately','splits':summary}
    (plan_path.parent/'plan_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('plan',type=Path,nargs='?',default=HERE/'collection_plan_v2/plan.json');args=parser.parse_args()
    print(json.dumps(validate(args.plan),indent=2))
