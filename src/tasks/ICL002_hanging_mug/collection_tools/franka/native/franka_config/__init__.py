"""Reloaded-per-run Franka configuration; never import a simulator here."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import yaml

DEFAULT_PATH = Path(__file__).resolve().parent / 'franka.yml'


def keys(value, allowed, name):
    unknown=set(value)-set(allowed)
    if unknown:raise ValueError(f'{name}: unknown settings {sorted(unknown)}')


def vector(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value)!=size:
        raise ValueError(f'{name}: expected {size} numbers')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in value):
        raise ValueError(f'{name}: expected finite numbers')
    return [float(x) for x in value]


def unit(v, name):
    n=math.sqrt(sum(x*x for x in v))
    if n<1e-10:raise ValueError(name+': degenerate direction/quaternion')
    return [x/n for x in v]


def look_at_quaternion(pos, target, up):
    forward=unit([b-a for a,b in zip(pos,target)],'camera look_at')
    cross=lambda a,b:[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    right=unit(cross(forward,up),'camera up parallel to view')
    above=cross(right,forward)
    m=[[right[i],above[i],-forward[i]] for i in range(3)]
    trace=sum(m[i][i] for i in range(3))
    if trace>0:
        s=math.sqrt(trace+1)*2
        q=[s/4,(m[2][1]-m[1][2])/s,(m[0][2]-m[2][0])/s,(m[1][0]-m[0][1])/s]
    else:
        i=max(range(3),key=lambda i:m[i][i]);j=(i+1)%3;k=(i+2)%3
        s=math.sqrt(1+m[i][i]-m[j][j]-m[k][k])*2
        q=[0.,0.,0.,0.];q[0]=(m[k][j]-m[j][k])/s;q[i+1]=s/4
        q[j+1]=(m[j][i]+m[i][j])/s;q[k+1]=(m[k][i]+m[i][k])/s
    q=unit(q,'camera quaternion')
    return [-x for x in q] if q[0]<0 else q


def resolve_camera(c, name):
    keys(c,('pos','look_at','up','quat_wxyz','resolution','focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m','mount_link','visual'),name)
    c=deepcopy(c);c['pos']=vector(c['pos'],3,name+'.pos')
    if 'look_at' in c:
        if 'quat_wxyz' in c:raise ValueError(name+': choose look_at OR quat_wxyz, not both')
        c['look_at']=vector(c['look_at'],3,name+'.look_at')
        c['quat_wxyz']=look_at_quaternion(c['pos'],c['look_at'],vector(c.get('up',[0,0,1]),3,name+'.up'))
    else:c['quat_wxyz']=unit(vector(c['quat_wxyz'],4,name+'.quat_wxyz'),name)
    resolution=c['resolution']
    if len(resolution)!=2 or any(type(x)!=int or x<=0 or x%2 for x in resolution):
        raise ValueError(name+': H264 resolution must be two positive even integers')
    for k in ('focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm'):
        if not isinstance(c[k],(int,float)) or not math.isfinite(c[k]) or c[k]<=0:raise ValueError(name+'.'+k+' must be positive')
    near,far=vector(c['clipping_range_m'],2,name+'.clipping_range_m')
    if not 0<near<far:raise ValueError(name+': invalid clipping range')
    return c


def load_config(path=None):
    """Load afresh every time. The source file is authoritative, never snapshots."""
    # Shared FS hardware is authoritative; task CLI defaults cannot override it.
    # Frozen replay is explicit and must never be used for new collection.
    path=Path(os.environ.get('FRANKA_FROZEN_CONFIG') or '/autodl-fs/data/kangning/franka_config/franka.yml').expanduser().resolve()
    content=path.read_bytes();cfg=yaml.safe_load(content)
    if not isinstance(cfg,dict) or cfg.get('version')!=1:raise ValueError('Expected Franka config version 1')
    keys(cfg,('version','robot','table','camera_stand','physics','cameras'),'root')
    # Optional only for replaying historical snapshots that predate common tables.
    if 'table' in cfg:
        table=cfg['table']
        if not isinstance(table,dict):raise ValueError('table must be a mapping')
        keys(table,('size_m','center_m'),'table')
        table['size_m']=vector(table.get('size_m'),3,'table.size_m')
        table['center_m']=vector(table.get('center_m'),3,'table.center_m')
        if any(x<=0 for x in table['size_m']):raise ValueError('table.size_m must be positive')
        if table['center_m'][2]+table['size_m'][2]/2<=0:raise ValueError('table surface must be above world Z=0')
    if 'camera_stand' in cfg:
        stand=cfg['camera_stand']
        if not isinstance(stand,dict):raise ValueError('camera_stand must be a mapping')
        keys(stand,('usd','source','anchor_pos_m','quat_wxyz','native_height_m','top_clearance_above_optical_center_m','mounting_style','support_surface_z_m'),'camera_stand')
        stand['anchor_pos_m']=vector(stand['anchor_pos_m'],3,'camera_stand.anchor_pos_m')
        stand['quat_wxyz']=unit(vector(stand['quat_wxyz'],4,'camera_stand.quat_wxyz'),'camera_stand.quat_wxyz')
        for key in ('native_height_m','top_clearance_above_optical_center_m'):
            value=stand[key]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError('camera_stand.'+key+' must be positive')
        stand['usd']=str(path.parent/stand['usd'])
        if not Path(stand['usd']).is_file():raise FileNotFoundError(stand['usd'])
    if cfg.get('camera_stand',{}).get('mounting_style')=='level_table_native_flat_base':
        cfg['camera_stand']['support_surface_z_m']=table_top_z(cfg)
    robot=cfg['robot'];robot['initial_joint_pos']=vector(robot['initial_joint_pos'],7,'robot.initial_joint_pos')
    keys(robot,('usd_path','arm_joint_names','finger_joint_names','tcp_parent_link','tcp_offset_m','fingertip_offset_m','gripper_open_m','gripper_close_m','initial_joint_pos','single_arm','arms'),'robot')
    if len(robot['arm_joint_names'])!=7 or len(robot['finger_joint_names'])!=2:raise ValueError('Franka requires 7 arm and 2 finger joints')
    if robot['single_arm'] not in ('left','right'):raise ValueError('single_arm must be left or right')
    keys(robot['arms'],('left','right'),'robot.arms')
    for side in ('left','right'):
        keys(robot['arms'][side],('base_pos','base_quat_wxyz','initial_joint_pos'),side)
        arm=robot['arms'][side];arm['base_pos']=vector(arm['base_pos'],3,side+'.base_pos')
        arm['base_quat_wxyz']=unit(vector(arm['base_quat_wxyz'],4,side+'.base_quat_wxyz'),side)
        if 'initial_joint_pos' in arm:
            arm['initial_joint_pos']=vector(arm['initial_joint_pos'],7,side+'.initial_joint_pos')
    for key in ('tcp_offset_m','fingertip_offset_m'):
        if not isinstance(robot[key],(int,float)) or not math.isfinite(robot[key]) or robot[key]<=0:raise ValueError(key+' must be positive')
    if not 0<robot['gripper_open_m']<=.04 or not -.01<=robot['gripper_close_m']<robot['gripper_open_m']:
        raise ValueError('Franka finger targets must respect open <=.04 and close >=-.01')
    cams=cfg['cameras'];keys(cams,('fps','head','wrist','front'),'cameras');fps=cams['fps']
    if 'physics' in cfg:
        keys(cfg['physics'],('dt_s',),'physics')
    dt=physics_dt(cfg)
    if not math.isfinite(dt) or dt<=0:raise ValueError('physics.dt_s must be finite and positive')
    if type(fps)!=int or fps<=0 or 1/(fps*dt)<1:
        raise ValueError('cameras.fps must be positive and not exceed the physics rate')
    for name in ('head','wrist'):cams[name]=resolve_camera(cams[name],'cameras.'+name)
    keys(cams['front'],('cam_left_front','cam_right_front'),'cameras.front')
    for name in ('cam_left_front','cam_right_front'):cams['front'][name]=resolve_camera(cams['front'][name],name)
    robot['usd_path']=str((path.parent/robot['usd_path']).resolve())
    if not Path(robot['usd_path']).is_file():raise FileNotFoundError(robot['usd_path'])
    visual=cams['wrist'].get('visual')
    if visual is not None:
        if not isinstance(visual,dict):raise ValueError('cameras.wrist.visual must be a mapping')
        keys(visual,('enabled','usd_path','model','mount_anchor_m','bracket_width_m','bracket_thickness_m','bracket_enabled'),'cameras.wrist.visual')
        if type(visual.get('enabled')) is not bool:raise ValueError('wrist visual enabled must be boolean')
        if visual['enabled']:
            visual['usd_path']=str((path.parent/visual['usd_path']).resolve())
            if not Path(visual['usd_path']).is_file():raise FileNotFoundError(visual['usd_path'])
            visual['mount_anchor_m']=vector(visual['mount_anchor_m'],3,'wrist.visual.mount_anchor_m')
            for key in ('bracket_width_m','bracket_thickness_m'):
                if isinstance(visual[key],bool) or not isinstance(visual[key],(int,float)) or not math.isfinite(visual[key]) or visual[key]<=0:raise ValueError('Invalid camera bracket dimension')
            from .wrist_visual import compose_robot_visual
            robot['usd_path'],cfg['_wrist_visual_overlay']=compose_robot_visual(robot['usd_path'],cams['wrist'],Path(__file__).resolve().parents[1]/'.runtime_cache/franka_wrist_visual')
    cfg['_source']=str(path);cfg['_sha256']=hashlib.sha256(content).hexdigest();cfg['_input_yaml']=content.decode()
    return cfg


def save_snapshot(out, cfg):
    """Keep the exact input and resolved values alongside each run's results."""
    out=Path(out)
    resolved={k:v for k,v in cfg.items() if k!='_input_yaml'}
    (out/'franka_config_used.yml').write_text(yaml.safe_dump(resolved,sort_keys=False))
    (out/'franka_config_input.yml').write_text(cfg['_input_yaml'])
    return {'source':cfg['_source'],'sha256':cfg['_sha256'],'snapshot':'franka_config_used.yml'}


def scene_robots(cfg, sides=('left','right')):
    r=cfg['robot']
    return {s:dict(base_xyz=deepcopy(r['arms'][s]['base_pos']),
        base_quat_wxyz=deepcopy(r['arms'][s]['base_quat_wxyz']),
        initial_joint_radians=deepcopy(r['initial_joint_pos'])) for s in sides}


def camera_scene_config(cfg):
    cams=deepcopy(cfg['cameras']);head=cams.pop('head');head['name']='common_franka_head'
    cams['head']={'active':0,'presets':[head]}
    return cams


def front_specs(cfg):
    return {name:{**deepcopy(c),'position_xyz_m':deepcopy(c['pos']),
                  'target_xyz_m':deepcopy(c.get('look_at'))} for name,c in cfg['cameras']['front'].items()}


def physics_dt(cfg):
    return float(cfg.get('physics',{}).get('dt_s',.004))


def table_top_z(cfg):
    """Derived height; never maintain a second editable top-height value."""
    t=cfg['table']
    return float(t['center_m'][2]+t['size_m'][2]/2)


def table_scene_config(cfg):
    if 'table' not in cfg:return None
    return {'size':deepcopy(cfg['table']['size_m']),'center':deepcopy(cfg['table']['center_m'])}


def sorting_table_config(cfg, fallback=None):
    """ICL036 table schema with explicit center and thickness for spawning."""
    if 'table' not in cfg:
        if fallback is None:raise ValueError('No table in common config or task fallback')
        return deepcopy(fallback)
    size=cfg['table']['size_m'];center=cfg['table']['center_m']
    return {'width_m':size[0],'depth_m':size[1],'thickness_m':size[2],
            'center_m':deepcopy(center),'surface_z_m':table_top_z(cfg)}


def apply_scene_config(scene, cfg, include_table=True):
    scene=deepcopy(scene);r=cfg['robot']
    scene['robots']={**deepcopy(r),'type':'dual_franka','rest_joints':deepcopy(r['initial_joint_pos'])}
    scene['cameras']=camera_scene_config(cfg)
    if 'camera_stand' in cfg:scene['camera_stand']=deepcopy(cfg['camera_stand'])
    scene['physics_dt_s']=physics_dt(cfg)
    scene['franka_config_source']={'path':cfg['_source'],'sha256':cfg['_sha256']}
    table=table_scene_config(cfg) if include_table else None
    if table is not None:
        old=scene.get('table',{})
        old_top=scene.get('layout_surface_z_m')
        if old_top is None and 'center' in old and 'size' in old:
            old_top=old['center'][2]+old['size'][2]/2
        new_top=table_top_z(cfg);delta=0. if old_top is None else new_top-float(old_top)
        # XY remains the task layout; absolute shoe/target heights follow the support surface.
        for obj in scene.get('objects',{}).values():
            if not isinstance(obj,dict):continue
            for key in ('pos','target_position'):
                value=obj.get(key)
                if isinstance(value,(list,tuple)) and len(value)==3:
                    obj[key]=[value[0],value[1],float(value[2])+delta]
        scene['table']=table
        scene['layout_surface_z_m']=new_top
        scene['table_config_source']=deepcopy(scene['franka_config_source'])
    return scene


def native_camera_profile(cfg, name='head'):
    # Lazy import: this module remains usable before AppLauncher.
    from shared_runtime.official_environment import CameraProfile
    h=cfg['cameras'][name]
    return CameraProfile(position=tuple(h['pos']),quaternion_wxyz=tuple(h['quat_wxyz']),
        resolution=tuple(h['resolution']),focal_length_mm=h['focal_length_mm'],
        horizontal_aperture_mm=h['horizontal_aperture_mm'],vertical_aperture_mm=h['vertical_aperture_mm'],
        clipping_range_m=tuple(h['clipping_range_m']),fps=cfg['cameras']['fps'],camera_name='cam_'+name)


def install_native_robot_factory(cfg):
    """Configure RoboDojo's per-process factory without editing shared files."""
    from env.robot_manager.robot_config import franka
    original=getattr(franka,'_common_original_factory',franka.get_robot_config)
    franka._common_original_factory=original
    r=deepcopy(cfg['robot'])
    def factory():
        result=original();result.spawn.usd_path=r['usd_path']
        joints=dict(zip(r['arm_joint_names'],r['initial_joint_pos']))
        joints.update({name:r['gripper_open_m'] for name in r['finger_joint_names']})
        result.init_state.joint_pos=joints
        return result
    franka.get_robot_config=factory


def apply_native_home(env,cfg,sides):
    """Use configured joints for both state and command, then reset references."""
    import torch
    r=cfg['robot']
    if len(env.robot_manager.robot_key)!=len(sides):raise ValueError('Robot count mismatch')
    for side,asset in zip(sides,env.robot_manager.robot_key):
        q=asset.data.default_joint_pos.clone()
        initial=r['arms'][side].get('initial_joint_pos',r['initial_joint_pos'])
        for name,value in zip(r['arm_joint_names'],initial):q[:,asset.joint_names.index(name)]=value
        for name in r['finger_joint_names']:q[:,asset.joint_names.index(name)]=r['gripper_open_m']
        asset.data.default_joint_pos[:]=q
        asset.write_joint_state_to_sim(q,torch.zeros_like(q));asset.set_joint_position_target(q)
    env.robot_manager.set_origin_endpose();env.robot_manager.set_robot_init_state()


if __name__=='__main__':print(json.dumps(load_config(),ensure_ascii=False,indent=2))


def load_task_bundle(config_path=None, resources_path=None):
    """One CPU-only entry for current hardware and shared asset locations.

    Task objects/goals/layouts remain task-owned. Never freeze this at module import.
    """
    path=Path(resources_path or DEFAULT_PATH.parent/'resources.json').resolve()
    raw=path.read_bytes();resources=json.loads(raw)
    if resources.get('schema_version')!=1:raise ValueError('Expected shared resources schema_version=1')
    profile_path=DEFAULT_PATH.parent/'collection_profile.yml'
    profile_raw=profile_path.read_bytes();profile=yaml.safe_load(profile_raw)
    if profile.get('version')!=1:raise ValueError('Expected shared collection profile version 1')
    if not 0<float(profile['physics_dt_s'])*int(profile['fps'])<=1:raise ValueError('Invalid shared capture clock')
    for color,rgb in profile['lighting']['colors'].items():
        if any(v<0 or v>1 for v in vector(rgb,3,'lighting.'+color)):raise ValueError('Light RGB outside 0..1')
    return {'common':load_config(config_path),'resources':resources,
            'resources_source':str(path),'resources_sha256':hashlib.sha256(raw).hexdigest(),
            'collection_profile':profile,'collection_profile_source':str(profile_path),
            'collection_profile_sha256':hashlib.sha256(profile_raw).hexdigest(),
            'collection_profile_input':profile_raw.decode('utf-8')}


def save_task_bundle(out, bundle):
    """Snapshot hardware plus exact shared-resource manifest for a new task run."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    record=save_snapshot(out,bundle['common'])
    (out/'shared_resources_used.json').write_text(json.dumps({
        'source':bundle['resources_source'],'sha256':bundle['resources_sha256'],
        'resources':bundle['resources']},ensure_ascii=False,indent=2)+'\n')
    if 'collection_profile' in bundle:
        (out/'franka_collection_profile_input.yml').write_text(bundle['collection_profile_input'])
        (out/'franka_collection_profile_used.json').write_text(json.dumps({
            'source':bundle['collection_profile_source'],'sha256':bundle['collection_profile_sha256'],
            'profile':bundle['collection_profile']},ensure_ascii=False,indent=2)+'\n')
    return record

# Hardware loading delegates to the sole shared implementation (task resources remain local).
import importlib.util as _shared_importlib
import sys as _shared_sys
_shared_module_name = '_kangning_authoritative_franka_hardware'
if _shared_module_name not in _shared_sys.modules:
    _shared_spec = _shared_importlib.spec_from_file_location(_shared_module_name, '/autodl-fs/data/kangning/franka_config/__init__.py', submodule_search_locations=['/autodl-fs/data/kangning/franka_config'])
    _shared_module = _shared_importlib.module_from_spec(_shared_spec)
    _shared_sys.modules[_shared_module_name] = _shared_module
    _shared_spec.loader.exec_module(_shared_module)
load_config = _shared_sys.modules[_shared_module_name].load_config
