"""Offline layout preflight; physical execution remains a separate acceptance gate."""
from pathlib import Path
from functools import lru_cache
import datetime, json, time
import numpy as np
from layout import sample
from hard_clutter import placement_for_manifest, balanced_sampler, VERSION
from hard_profile import config, BATCH_SEED
import shared_runtime.hard_scene as shared

ROOT = Path(__file__).resolve().parents[2]


def verify_geometry(plan):
    placement = plan['placement']
    bounds = np.asarray(placement['table_bounds_xy'])
    boxes = np.asarray(placement['protected_regions'])
    items = plan['distractors']
    assert 9 <= len(items) <= 11
    assert len({x['asset']['id'] for x in items}) == len(items)
    assert placement['distribution']['passed']
    assert placement['distribution']['front_count'] >= (len(items)+1)//2
    assert placement['distribution']['front_visible_count'] >= 2
    assert placement['distribution']['front_count'] + placement['distribution']['back_count'] == len(items)
    clearance = plan['config']['clearance_m']
    for i, item in enumerate(items):
        xy = np.asarray(item['position_xyz_m'][:2]);radius = item['footprint_radius_m']
        assert np.all(xy-radius-clearance >= bounds[:2]-1e-9)
        assert np.all(xy+radius+clearance <= bounds[2:]+1e-9)
        distances = np.linalg.norm(xy-np.clip(xy, boxes[:, :2], boxes[:, 2:]), axis=1)
        assert np.all(distances > radius+clearance)
        for other in items[:i]:
            assert np.linalg.norm(xy-np.asarray(other['position_xyz_m'][:2])) > radius+other['footprint_radius_m']+clearance


def main():
    # Validate every USD/texture once, then reuse that same immutable catalog for CPU plans.
    shared.load_distractor_catalog = lru_cache()(shared.load_distractor_catalog)
    start = time.time();plans = {};rejected = [];previews = []
    for slot in range(75):
        selected = []
        for seed in range(710000+slot*100, 710100+slot*100):
            _, manifest = sample(seed, 'hard');placement, edges = placement_for_manifest(manifest)
            try:
                plan = balanced_sampler(edges)(seed, episode_index=slot, batch_seed=BATCH_SEED,
                    config=config(slot), light_paths=['/World/background'], **placement)
                verify_geometry(plan)
            except ValueError as exc:
                rejected.append(dict(slot=slot, seed=seed, error=str(exc)));continue
            selected.append(dict(seed=seed, count=len(plan['distractors']),
                distribution=plan['placement']['distribution'],
                selected_asset_ids=[x['asset']['id'] for x in plan['distractors']]))
            if len(selected) == 1 and slot in (0, 1, 50, 51):
                previews.append(dict(slot=slot, manifest=manifest, plan=plan))
            if len(selected) == 5:break
        if len(selected) != 5:raise RuntimeError(f'Slot{slot}: fewer than five feasible seeds')
        plans[str(slot)] = selected
        print('PREFLIGHT',slot,len(selected),'total_rejected',len(rejected),flush=True)
    report = dict(prepared_at=datetime.datetime.now().astimezone().isoformat(),
        layout_version='hard_final_half_source', clutter_policy_version=VERSION, asset_order='sorted_by_id',
        geometry_preflight_only=True, physical_execution_pending=True,
        all75_slots_have5_geometry_feasible_seeds=True,
        checked_layouts=sum(map(len,plans.values())), elapsed_seconds=time.time()-start,
        plans=plans, rejected=rejected)
    (ROOT/'reports/hard_seed_plan_20261104.json').write_text(json.dumps(report,indent=2)+'\n')
    (ROOT/'reports/hard_both_sides_previews.json').write_text(json.dumps(previews,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    fig, axes = plt.subplots(2,2,figsize=(12,10))
    for ax, preview in zip(axes.flat,previews):
        manifest, plan = preview['manifest'],preview['plan']
        for item in manifest['objects']:
            from hard_clutter import object_box
            x1,y1,x2,y2=object_box(item)
            container=item['role']=='container'
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=container,
                facecolor='#d6e5ef' if container else 'none',edgecolor='#3778ac',linewidth=1.5))
            ax.text((x1+x2)/2,(y1+y2)/2,item['label'],ha='center',va='center',fontsize=7,color='#17436b')
        for item in plan['distractors']:
            x,y=item['position_xyz_m'][:2]
            ax.add_patch(Circle((x,y),item['footprint_radius_m'],facecolor='#ffa64d',alpha=.65))
            ax.text(x,y,item['asset']['id'],ha='center',va='center',fontsize=6)
        d=plan['placement']['distribution']
        ax.set_title(f"slot{preview['slot']} seed{manifest['seed']} front={d['front_count']} back={d['back_count']}")
        ax.set(xlim=(-.7,.7),ylim=(-.6,.5),xlabel='world X (m)',ylabel='world Y (m)');ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.suptitle('Hard final: at least half clutter on source side; blue=task objects, orange=clutter')
    fig.tight_layout();fig.savefig(ROOT/'reports/hard_both_sides_layout_preview.png',dpi=150);plt.close(fig)
    print('COMPLETE',report['checked_layouts'],report['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
