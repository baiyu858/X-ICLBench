"""Freeze profile-sized ICL002 scenes with visibility checks. CPU only."""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import os
import itertools
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = Path(os.environ.get('ROBODOJO_SHARED_RUNTIME','/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo'))
T02 = Path(os.environ.get('ICL002_T02_PACKAGE',str(SHARED/'task_packages/T02_hanging_mug')))
sys.path[:0] = [str(ROOT), str(SHARED), str(T02/'tools')]
sys.path.insert(0,os.environ.get('FRANKA_CONFIG_PACKAGE_ROOT',str(ROOT)))
from franka_config import load_task_bundle, save_task_bundle, apply_scene_config
from shared_runtime.distractor_assets import load_distractor_catalog
from t02_planning import catalog, world_hooks

SOURCES = {
    side: ROOT / f'native_tasks/icl002_hanging_mug_franka_{side}_fast30_close_smooth'
    for side in ('left', 'right')
}
STYLES = ['red_white_diamond', 'sage_white_woven', 'yellow_white_woven', 'beige', 'purple', 'blue']
ROOMS = ['Simple_Room_blue', 'Simple_Room_green', 'Simple_Room_magenta', 'Simple_Room_purple', 'Simple_Room_teal']
CLUTTER_IDS = [
    'eraser','tape_roll','key','starfruit','mandarin','peach','pear','pumpkin',
    'onion','potato','green_pepper','square_block_1','square_block_2',
    'square_block_3','square_block_4','square_block_5','building_block_red',
    'building_block_yellow','building_block_blue','building_block_green',
    'button_red','button_yellow','button_blue','button_green','padlock',
    'screw','nut','plug','socket','rubiks_cube','earbud_case',
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def yaw_quat(q, angle):
    r = Rotation.from_euler('z', angle) * Rotation.from_quat([q[1], q[2], q[3], q[0]])
    x, y, z, w = r.as_quat()
    return [float(w), float(x), float(y), float(z)]


def box(spec, bounds):
    lo = np.array(bounds[0], float)
    hi = np.array(bounds[1], float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    q = spec['quat']
    r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
    pts = r.apply(corners) + np.array(spec['pos'])
    return pts.min(axis=0), pts.max(axis=0)


def visible(lo, hi, cam, margin=.025):
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    q = cam['quat_wxyz']
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    c = (corners - np.array(cam['pos'])) @ rot
    d = -c[:, 2]
    if (d <= cam['clipping_range_m'][0]).any():
        return False, None
    u = .5 + c[:, 0] / d * cam['focal_length_mm'] / cam['horizontal_aperture_mm']
    v = .5 - c[:, 1] / d * cam['focal_length_mm'] / cam['vertical_aperture_mm']
    uv = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
    return min(uv[:2]) >= margin and max(uv[2:]) <= 1-margin, uv


def gap(a, b):
    return float(np.linalg.norm(np.maximum(np.maximum(a[0][:2]-b[1][:2], b[0][:2]-a[1][:2]), 0)))


def check(scene, common, geom):
    objs = scene['objects']
    bounds = {
        'mug0': box(objs['mug0'], [geom['mugs']['2']['bounds_min_m'], geom['mugs']['2']['bounds_max_m']]),
        'cup_holder': box(objs['cup_holder'], [geom['rack']['bounds_min_m'], geom['rack']['bounds_max_m']]),
    }
    top = common['table']['center_m'][2] + common['table']['size_m'][2] / 2
    if abs(bounds['mug0'][0][2]-top) > .012 or abs(bounds['cup_holder'][0][2]-top) > .012:
        raise ValueError('Object bottom differs from common table top')
    table = common['table']; tlo = np.array(table['center_m'][:2])-np.array(table['size_m'][:2])/2
    thi = np.array(table['center_m'][:2])+np.array(table['size_m'][:2])/2
    projections = {}
    for name, (lo, hi) in bounds.items():
        if (lo[:2] < tlo+.03).any() or (hi[:2] > thi-.03).any():
            raise ValueError(f'{name} outside table')
        projections[name] = {}
        for cam_name, cam in [('head', common['cameras']['head']), *common['cameras']['front'].items()]:
            ok, uv = visible(lo, hi, cam)
            projections[name][cam_name] = uv
            if not ok: raise ValueError(f'{name} clipped in {cam_name}: {uv}')
    separation = gap(bounds['mug0'], bounds['cup_holder'])
    if not .035 <= separation <= .13:
        raise ValueError(f'Mug/rack footprint gap {separation:.3f} outside task envelope')
    centers = np.array([objs[k]['pos'] for k in ('mug0', 'cup_holder')])
    if np.linalg.norm(centers[0,:2]-centers[1,:2]) > .27:
        raise ValueError('Transport distance exceeds tested envelope')
    side=scene['collection_plan']['side']
    base=np.array(common['robot']['arms'][side]['base_pos'])
    gp=centers[0]+Rotation.from_quat(np.array(objs['mug0']['quat'])[[1,2,3,0]]).as_matrix()@np.array(min(geom['mugs']['2']['rim_grasps'],key=lambda p:abs(p['angle_rad']-math.pi))['grasp_local_m'])
    hook=max(world_hooks({'position_m':objs['cup_holder']['pos'],'quaternion_wxyz':objs['cup_holder']['quat']},geom),key=lambda x:x['position_m'][2])
    targets={'grasp':gp,'hook':np.array(hook['position_m'])}
    distances={k:float(np.linalg.norm(v-base)) for k,v in targets.items()}
    if any(not .18 < d < .80 for d in distances.values()):
        raise ValueError(f'Task point outside conservative arm reach: {distances}')
    return {'passed':True,'whole_bbox_visible_in':['head','cam_left_front','cam_right_front'],
            'projections_uv':projections,'object_bounds_m':{k:[a.tolist(),b.tolist()] for k,(a,b) in bounds.items()},
            'footprint_gap_m':separation,'task_point_distance_from_base_m':distances,
            'method':'whole 3D bounding boxes, three fixed camera frusta, table/spacing and arm radial envelope; physics execution pending'}


def choose_clutter(rng, scene, common, geom, assets, selected_ids):
    top = common['table']['center_m'][2] + common['table']['size_m'][2]/2
    occupied = [box(scene['objects']['mug0'],[geom['mugs']['2']['bounds_min_m'],geom['mugs']['2']['bounds_max_m']]),
                box(scene['objects']['cup_holder'],[geom['rack']['bounds_min_m'],geom['rack']['bounds_max_m']])]
    result = []
    for idx, asset_id in enumerate(selected_ids):
        asset=assets[asset_id]; size=np.array(asset['size_m']); scale=1.
        for _ in range(300):
            x=rng.uniform(-.24,.24);y=rng.uniform(.21,.34)
            lo=np.array([x-size[0]/2,y-size[1]/2,top]); hi=lo+size
            if any(gap((lo,hi),b)<(.055 if i<2 else .025) for i,b in enumerate(occupied)):continue
            ok,_=visible(lo,hi,common['cameras']['head'],margin=.035)
            if not ok:continue
            if any(not visible(lo,hi,cam,margin=.025)[0] for cam in common['cameras']['front'].values()):continue
            result.append({'asset_id':asset_id,'prim_path':f'/World/SharedClutter/item_{idx:02d}',
                           'position_xyz_m':[round(x,6),round(y,6),top],'yaw_deg':round(rng.uniform(-90,90),3),
                           'scale':scale,'size_m':asset['size_m'],'footprint_radius_m':float(np.linalg.norm(size[:2])/2),
                           'asset_sha256':asset.get('sha256')})
            occupied.append((lo,hi));break
        else:raise ValueError('No visible, clear clutter placement')
    return result


def appearance_pairs(counts, rng):
    total=sum(counts.values())
    sizes=[total//len(STYLES)+(index<total%len(STYLES)) for index in range(len(STYLES))]
    colors=('red','green','blue')
    for whites in itertools.product(*[sorted({size//2,(size+1)//2}) for size in sizes]):
        if sum(whites)!=counts['white']:continue
        def allocate(index, remaining, rows):
            if index==len(sizes):return rows if not any(remaining) else None
            colored=sizes[index]-whites[index]
            for extras in itertools.combinations(range(3),colored%3):
                values=[colored//3+(j in extras) for j in range(3)]
                rest=[a-b for a,b in zip(remaining,values)]
                if min(rest)<0:continue
                result=allocate(index+1,rest,rows+[values])
                if result is not None:return result
        rows=allocate(0,[counts.get(color,0) for color in colors],[])
        if rows is not None:
            pairs=[]
            for index,style in enumerate(STYLES):
                pairs.extend([(style,'white')]*whites[index])
                for color,value in zip(colors,rows[index]):pairs.extend([(style,color)]*value)
            rng.shuffle(pairs)
            return pairs
    raise ValueError('No balanced table/light allocation satisfies the shared quotas')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'collection_plan_v6_public150')
    parser.add_argument('--franka-config',type=Path)
    args=parser.parse_args()
    out=args.out.resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir()
    bundle=load_task_bundle(args.franka_config); common=bundle['common']; save_task_bundle(out,bundle)
    profile=bundle['collection_profile']
    lights=profile['lighting']['colors']
    catalog_path=Path(bundle['resources']['hard_distractors']['catalog'])
    cat=load_distractor_catalog(catalog_path); assets={a['id']:a for a in cat['assets']};geom=catalog()
    rng=random.Random(20261107)
    pool=list(CLUTTER_IDS);rng.shuffle(pool)
    (out/'clutter_pool.json').write_text(json.dumps({'task':'ICL002_hanging_mug','kind':'hard_visual_only',
        'catalog_path':str(catalog_path),'catalog_sha256':cat['sha256'],
        'excluded_as_target_like':['ceramic_cup','pink_cup'],
        'assets':[{k:assets[name].get(k) for k in ('id','kind','path','size_m','sha256','tags')}
                  for name in pool]},indent=2)+'\n')
    with (out/'clutter_pool.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=('asset_id','label_zh','kind','size_xyz_m','source_path','sha256','tags'))
        writer.writeheader()
        for name in pool:
            asset=assets[name]
            writer.writerow({'asset_id':name,'label_zh':asset.get('label_zh',''),'kind':asset['kind'],
                             'size_xyz_m':'|'.join(str(x) for x in asset['size_m']),
                             'source_path':asset.get('path',''),'sha256':asset.get('sha256',''),
                             'tags':'|'.join(asset.get('tags',[]))})
    quotas=profile['collection']['episodes_per_split']
    light_counts=profile['collection']['lighting_counts']
    combinations=appearance_pairs(light_counts['hard'],rng)
    assert len(combinations)==quotas['hard']
    assert light_counts['clean'].get('white')==quotas['clean']
    rows=[]
    for split in ('clean','hard'):
        for index in range(int(quotas[split])):
            side=('left' if (index+(split=='hard'))%2==0 else 'right')
            source=SOURCES[side]
            base=yaml.safe_load((source/'scene_icl002.yml').read_text())
            accepted=None
            for attempt in range(1000):
                scene=copy.deepcopy(base)
                # Hardware belongs only to the live shared Franka bundle.
                for key in ('robots','cameras','table','camera_stand','initial_pose_override'):
                    scene.pop(key,None)
                mug=scene['objects']['mug0'];rack=scene['objects']['cup_holder']
                # Keep the known reach corridor while moving both physical objects independently.
                common_shift=[rng.uniform(-.022,.022),rng.uniform(-.018,.018)]
                mug_shift=[common_shift[0]+rng.uniform(-.009,.009),common_shift[1]+rng.uniform(-.009,.009)]
                rack_shift=[common_shift[0]+rng.uniform(-.009,.009),common_shift[1]+rng.uniform(-.009,.009)]
                mug['pos'][:2]=[round(a+b,6) for a,b in zip(mug['pos'][:2],mug_shift)]
                rack['pos'][:2]=[round(a+b,6) for a,b in zip(rack['pos'][:2],rack_shift)]
                mug['quat']=yaw_quat(mug['quat'],math.radians(rng.uniform(-3,3)))
                rack['quat']=yaw_quat(rack['quat'],math.radians(rng.uniform(-3,3)))
                style,light=('clean','white') if split=='clean' else combinations[index]
                room='Simple_Room_nolight' if split=='clean' else ROOMS[index%len(ROOMS)]
                if split=='hard':
                    scene['environment']['room']['usd']=f'Room/{room}/base0.usd'
                    scene['lights']['presets']=[{'name':light,'type':'dome','intensity':float(profile['lighting']['lights']['background']['intensity']),'color_rgb':lights[light],
                                                 'texture':'Background/brown_photostudio_02_4k.hdr'}]
                    scene['lights']['active']=0
                scene['collection_plan']={'version':'icl002_franka_v6_public150','split':split,'episode_id':index,
                    'side':side,'seed':20261107+100000*(split=='hard')+index*1009,'table_style':style,
                    'light':light,'room':room,'source_scene':str(source/'scene_icl002.yml'),
                    'common_sha256':common['_sha256'],'collection_profile_sha256':bundle['collection_profile_sha256'],'shared_clutter_catalog':str(catalog_path),
                    'shared_clutter_catalog_sha256':cat['sha256']}
                try:
                    merged=apply_scene_config(scene,common)
                    distances={arm:float(np.linalg.norm(np.array(merged['objects']['mug0']['pos'][:2])-np.array(base['base_pos'][:2]))) for arm,base in common['robot']['arms'].items()}
                    nearest=min(distances,key=distances.get)
                    if side!=nearest:raise ValueError('Candidate does not match nearest-arm rule')
                    scene['collection_plan']['arm_selection']={'method':'nearest_base_xy','distances_m':distances,'selected':nearest}
                    checks=check(merged,common,geom)
                    if split=='hard':
                        selected=[pool[(index*4+j)%len(pool)] for j in range(4)]
                        scene['shared_clutter']=choose_clutter(rng,merged,common,geom,assets,selected)
                    accepted=(scene,checks,attempt+1)
                    break
                except ValueError:continue
            if accepted is None:raise RuntimeError(f'Cannot design {split} {index}')
            scene,checks,attempts=accepted
            ep=out/split/f'episode_{index:03d}'
            ep.mkdir(parents=True)
            scene_path=ep/'scene_icl002.yml';scene_path.write_text(yaml.safe_dump(scene,sort_keys=False))
            layout={'task':'ICL002_hanging_mug','split':split,'episode_id':index,'side':side,
                    'seed':scene['collection_plan']['seed'],'arm_selection':scene['collection_plan']['arm_selection'],'objects':{k:{'usd':v['usd'],'pos':v['pos'],'quat':v['quat']} for k,v in scene['objects'].items()},
                    'shared_clutter':scene.get('shared_clutter',[]),'appearance':{k:scene['collection_plan'][k] for k in ('table_style','light','room')},
                    'common_sha256':common['_sha256'],'collection_profile_sha256':bundle['collection_profile_sha256'],'scene_sha256':sha(scene_path)}
            (ep/'layout.json').write_text(json.dumps(layout,indent=2)+'\n')
            (ep/'checks.json').write_text(json.dumps({**checks,'attempts':attempts},indent=2)+'\n')
            rows.append({'split':split,'episode_id':index,'side':side,'seed':layout['seed'],
                         'mug_x':scene['objects']['mug0']['pos'][0],'mug_y':scene['objects']['mug0']['pos'][1],
                         'arm_selection':'nearest_base_xy','left_distance_m':distances['left'],'right_distance_m':distances['right'],
                         'rack_x':scene['objects']['cup_holder']['pos'][0],'rack_y':scene['objects']['cup_holder']['pos'][1],
                         'table_style':layout['appearance']['table_style'],'light':layout['appearance']['light'],
                         'room':layout['appearance']['room'],'clutter_count':len(layout['shared_clutter']),
                         'clutter_ids':'|'.join(item['asset_id'] for item in layout['shared_clutter']),
                         'allowed_clutter_pool':str(out/'clutter_pool.csv') if split=='hard' else '',
                         'footprint_gap_m':round(checks['footprint_gap_m'],4),'static_check':'passed','physx':'pending',
                         'scene':str(scene_path),'scene_sha256':sha(scene_path)})
    with (out/'layout150.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (out/'plan.json').write_text(json.dumps({'version':'icl002_franka_v6_public150','count':len(rows),
        'clean':quotas['clean'],'hard':quotas['hard'],'common_sha256':common['_sha256'],'clutter_catalog_sha256':cat['sha256'],
        'collection_profile_sha256':bundle['collection_profile_sha256'],
        'clutter_pool_file':str(out/'clutter_pool.json'),'clutter_pool_csv':str(out/'clutter_pool.csv'),
        'allowed_clutter_ids':pool,
        'status':'designed_static_checked_physics_pending','rows':rows},indent=2)+'\n')
    print(out)


if __name__=='__main__':main()
