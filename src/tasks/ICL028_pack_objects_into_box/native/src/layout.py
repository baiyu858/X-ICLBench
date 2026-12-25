"""Human-like reachable Clean layouts, fixed assets/appearance, persisted full poses."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
TABLE_Z=.765
VERSION='icl028_clean_v2_spatial'

def sample(seed,profile='clean'):
    if profile!='clean':raise ValueError('Hard is disabled pending explicit user definition')
    spec=json.loads((ROOT/'configs/task_spec.json').read_text())
    asset_spec=json.loads((ROOT/'assets/asset_manifest.json').read_text())
    assets={a['label']:a for a in asset_spec['assets']}
    rng=np.random.default_rng(seed);style=int(seed)%3
    # Both source and box are in the useful overlap of the official dual-X5 workspace.
    bx=float(rng.uniform(-.075,.035));by=float(rng.uniform(-.075,-.025));yaw=float(rng.uniform(-.12,.12))
    if seed==28000:bx,by,yaw=-.025,-.035,0.
    box_xy=np.array([bx,by]);r=Rotation.from_euler('z',yaw).as_matrix()
    if style==0:
        offsets=np.array([[.19,-.02],[.20,-.13],[.08,-.22],[-.05,-.22],[.22,.09]])
    elif style==1:
        offsets=np.array([[.18,-.06],[.19,.08],[-.16,.07],[-.17,-.06],[-.13,-.19]])
    else:
        offsets=np.array([[.20,.015],[.09,-.19],[-.16,-.02],[.07,.16],[-.07,.17]])
    # Reuse ICL030's reachable-zone assignment instead of fixing each color
    # to one spot. Long pieces share proven long-piece zones, small cubes
    # permute among the three small-piece zones; appearance/physics stay fixed.
    assignment=np.r_[rng.permutation(2),2+rng.permutation(3)].astype(int)
    offsets=offsets[assignment]
    layout={'Rigid':{},'Geometry':{},'ProhibitedArea':[]};models=[]
    def add(label,xy,yaw):
        a=assets[label];p=[float(xy[0]),float(xy[1]),TABLE_Z-float(a['low_m'][2])+.001]
        q=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
        rec={'category':'icl028','category_idx':a['index'],'group':None,'xlim':[p[0],p[0]],'ylim':[p[1],p[1]],'zlim':None,
             'qpos':q,'rotate_deg':0,'rotate_rand':False,'relative_plane':'Table','place_tag':None,'margin':.005,
             'check_mode':'bbox','need_check_stable':True,'label':label,'default_pos':p,'default_ori':q,'scale':[1.,1.,1.],
             'physics':{'type':'rigid','mass':a['mass_kg'],'static_friction':.8,'dynamic_friction':.7,'restitution':0.}}
        layout['Rigid'].setdefault('icl028',[]).append(rec)
        models.append({**a,'role':'container' if label=='pack_box' else 'target','position_m':p,'quaternion_wxyz':q})
    add('pack_box',box_xy,yaw)
    occupied=[]
    for i,obj in enumerate(spec['objects']):
        label=obj['label'];ext=np.asarray(assets[label]['extents_m'])
        for attempt in range(200):
            xy=box_xy+(r@np.r_[offsets[i]+rng.uniform(-.040,.040,2),0])[:2]
            angle=float(rng.uniform(-math.pi,math.pi))
            if seed==28000:
                xy=box_xy+offsets[i];angle=0.
            c,s=abs(math.cos(angle)),abs(math.sin(angle));half=np.array([c*ext[0]+s*ext[1],s*ext[0]+c*ext[1]])/2
            local=(np.r_[xy-box_xy,0]@r)[:2]
            if not (-.28<xy[0]<.28 and -.30<xy[1]<.16):continue
            if np.all(np.abs(local)<np.array(spec['box']['inner_xy_m'])/2+.035+max(half)):continue
            if not all(np.any(np.abs(xy-other)>half+ohalf+.018) for other,ohalf in occupied):continue
            break
        else:raise RuntimeError('Could not sample separated, human-like source layout')
        occupied.append((xy,half));add(label,xy,angle)
    slots={o['label']:o['slot_xy_m'] for o in spec['objects']}
    return layout,{'task_id':'ICL028','profile':profile,'seed':int(seed),'layout_version':VERSION,'layout_style':style,
        'instruction':spec['instruction'],'objects':models,'slots_local_xy':slots,
        'asset_profile':spec['asset_profile'],'box_yaw_rad':yaw,
        'zone_assignment':assignment.tolist(),'position_jitter_half_width_m':.040,
        'layout_generation':'reachable long-piece swap and small-piece permutation with independent spatial jitter',
        'environment':{'table_color_rgb':[.352332,.250585,.149786],'lighting_scale':1.,'distractors':[]},
        'source_layout_sha256':hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=28000);a=parser.parse_args()
    layout,manifest=sample(a.seed);print(json.dumps(manifest,indent=2))
