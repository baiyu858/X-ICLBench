"""Deterministic saved RoboDojo layouts; seed changes only allowed variables."""
from pathlib import Path
import hashlib,json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TABLE_Z=.765

def asset_map():
    return {(a['kind'],a['category'],a['index']):a for a in json.loads((ROOT/'assets/asset_manifest.json').read_text())['assets']}

def sample(seed,profile='clean'):
    if profile not in ('clean','hard'):raise ValueError('Unknown profile')
    rng=np.random.default_rng(seed);assets=asset_map();layout={'Geometry':{},'Rigid':{},'ProhibitedArea':[]};items=[]
    hull_file=ROOT/'assets/geometry_hulls.json'
    hulls=json.loads(hull_file.read_text()) if hull_file.exists() else {}
    def add(kind,cat,idx,label,xy,yaw=0,role='target',floor=TABLE_Z):
        a=assets[(kind,cat,idx)];scale=.8125 if cat=='figurine' else 1.
        p=[float(xy[0]),float(xy[1]),float(floor-scale*a['low_m'][2]+.001)]
        q=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
        rec={'category':cat,'category_idx':idx,'group':None,'xlim':[p[0],p[0]],'ylim':[p[1],p[1]],'zlim':None,
             'qpos':q,'rotate_deg':0,'rotate_rand':False,'relative_plane':'Table','place_tag':None,'margin':.005,
             'check_mode':'bbox','need_check_stable':True,'label':label,'default_pos':p,'default_ori':q,'scale':[scale,scale,scale],
             'physics':{'mass':.08 if cat=='figurine' else .035,'static_friction':.6,'dynamic_friction':.6,'type':kind.lower()}}
        layout[kind].setdefault(cat,[]).append(rec)
        items.append({'label':label,'category':cat,'model_index':idx,'kind':kind,'role':role,'position_m':p,'quaternion_wxyz':q,
                      'extents_m':(np.asarray(a['extents_m'])*scale).tolist(),'low_m':(np.asarray(a['low_m'])*scale).tolist(),
                      'high_m':(np.asarray(a['high_m'])*scale).tolist(),'scale_from_canonical_usd':scale})
        hull=hulls.get(f'{kind}/{cat}/{idx}')
        if hull is not None:
            items[-1]['support_vertices_m']=(np.asarray(hull['support_vertices_m'])*scale).tolist()
            items[-1]['support_geometry_method']=hull['method']
        return p
    # Keep color/category mapping fixed while permuting container positions.
    # Targets stay in the destination's arm workspace instead of demanding
    # impossible cross-arm transfers merely to increase spatial variation.
    jitter=rng.uniform([-.010,-.030],[.010,.030],size=(3,2))
    global_shift=rng.uniform([-.015,-.005],[.015,.015])
    bin_slot_assignment=rng.permutation(3)
    bins=[]
    for i,slot in enumerate(bin_slot_assignment):
        x=(-.28,0.,.28)[slot]
        p=add('Geometry','basket',i+2,'basket'+str(i),np.array([x,.025])+global_shift+jitter[i],role='container');bins.append(p)
    # Fixed nonoverlapping destination slots, independent of initial inventory.
    slots={'cat0_0':[-.059,-.034],'cat0_1':[.059,-.034],'cat0_2':[0.,.032],
           'cat1_0':[0.,-.024],'cat1_1':[0.,.024],'cat2_0':[-.047,0.],'cat2_1':[.047,0.]}
    inventory=[('figurine',0,3),('pen',0,2),('watch',1,2)]
    # A category may be absent or partially sorted initially, never complete.
    # At least one real transfer remains in each of the three categories.
    sorted_counts=[int(rng.integers(n)) for _,_,n in inventory]
    pending=[];initially_sorted=[]
    for category,(cat,idx,count) in enumerate(inventory):
        b=bins[category];floor=b[2]-.0385+.006
        for i in range(count):
            label=f'cat{category}_{i}'
            if i<sorted_counts[category]:
                add('Rigid',cat,idx,label,np.array(b[:2])+slots[label],role='already_sorted',floor=floor)
                initially_sorted.append(label)
            else:pending.append((cat,idx,label))
    # Eight separated zones accommodate all seven targets when every bin is empty.
    rows=(-.275,-.16) if profile=='hard' else (-.33,-.19)
    zones=np.array([[x,y] for x in (-.33,-.11,.11,.33) for y in rows])
    destination_x=np.array([bins[int(label[3])][0] for _,_,label in pending])
    for _ in range(10000):
        assignment=rng.permutation(len(zones))[:len(pending)]
        if np.all(np.abs(zones[assignment,0]-destination_x)<.245):break
    else:raise RuntimeError('No separated source zones in the destination arm workspaces')
    starts=zones[assignment]
    occupied=[]
    for (cat,idx,label),xy in zip(pending,starts):
        a=assets[('Rigid',cat,idx)];scale=.8125 if cat=='figurine' else 1.
        for attempt in range(100):
            delta=rng.uniform([-.022,-.014],[.022,.014]);yaw=float(rng.uniform(-.55,.55))
            center=np.array(xy)+delta;c,s=abs(math.cos(yaw)),abs(math.sin(yaw))
            extent=np.asarray(a['extents_m'][:2])*scale
            half=np.array([c*extent[0]+s*extent[1],s*extent[0]+c*extent[1]])/2
            if all(np.any(np.abs(center-op)>half+oh+.018) for op,oh in occupied):break
        else:raise RuntimeError('Could not sample separated target footprints')
        occupied.append((center,half))
        add('Rigid',cat,idx,label,center,yaw=yaw)
    environment={'table_color_rgb':[.352332,.250585,.149786],'lighting_scale':1.,'distractors':[]}
    manifest={'task_id':'ICL030','profile':profile,'seed':int(seed),'layout_version':('hard_final_half_source' if profile=='hard' else 'clean_reachable_inventory'),
              'bin_slot_assignment':bin_slot_assignment.tolist(),
              'zone_assignment':assignment.tolist(),'zone_labels':[p[2] for p in pending],
              'initially_sorted':initially_sorted,'initial_sorted_counts':dict(zip(('doll','pen','watch'),sorted_counts)),
              'instruction':json.loads((ROOT/'configs/task_spec.json').read_text())['instruction'],
              'mapping':{'0':'basket0','1':'basket1','2':'basket2'},'slots_local_xy':slots,'objects':items,'environment':environment,
              'source_layout_sha256':hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()}
    return layout,manifest
