"""Task-local same-topology switching; pose changes occur only before recording."""
import copy
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_module(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_clean(c, case):
    """Strictly limited to the verified clean cube/cabinet topology."""
    if c.capture:
        raise RuntimeError('Cannot switch a recording scene')
    if not case.startswith('clean/'):
        raise NotImplementedError('Hard target meshes and clutter need separate adapter')
    began = time.monotonic()
    path = c.TASK/'inputs/franka'/case/'effective_scene.json'
    effective = json.loads(path.read_text())
    source = Path(effective['source_layout'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == effective['source_layout_sha256']
    from franka_config import load_task_bundle
    bundle = load_task_bundle(config_path=c.TASK/'configs/franka.yml')
    assert bundle['common']['_sha256'] == effective['hardware_authority']['config_sha256']
    for key in ('environment','lights'):
        assert effective['runtime_source_scene_config'][key] == c.effective['runtime_source_scene_config'][key], ('unverified environment change',key)
    block = effective['runtime_source_scene_config']['objects']['block']
    cabinet = effective['cabinet']
    for key in ('usd', 'scale', 'raw_half_extent_m', 'mass_kg', 'color'):
        assert block[key] == c.block[key], ('unverified target topology', key)
    for key in ('usd','scale_xy','scale_z','drawer_level','appearance','body_mass_kg','drawer_mass_kg','slide_damping','slide_max_force'):
        assert cabinet[key] == c.cab[key], ('unverified cabinet topology', key)
    c.effective = effective
    c.bundle = bundle
    c.common = bundle['common']
    c.r = c.common['robot']
    c.cab = cabinet
    c.block = block
    c.source_case = case
    c.output_index = int(case.rsplit('_',1)[1])-1
    c.drawer_arm = 'left' if cabinet['pos_xy'][0] < 0 else 'right'
    c.object_arm = 'left' if block['pos_xy'][0]<0 else 'right'
    c.layout = copy.deepcopy(c.layout)
    target = c.layout['Rigid']['small_cube'][0]
    target['default_pos'] = [*block['pos_xy'], .765+block['raw_half_extent_m']*block['scale']+.001]
    import torch
    root_position = np.array([*cabinet['pos_xy'], .767+.8032590483865325*cabinet['scale_z']])
    q = Rotation.from_euler('z', cabinet['rotate_z_deg'], degrees=True).as_quat()[[3,0,1,2]]
    old_p,old_q=c.fixture.get_world_pose()
    if np.linalg.norm(np.asarray(old_p)-root_position)>1e-5 or abs(float(np.dot(np.asarray(old_q),q)))<1-1e-7:
        c.fixture.set_world_pose(torch.tensor(root_position,dtype=torch.float32),torch.tensor(q,dtype=torch.float32))
    # The articulation API updates the physical root; retain matching authoring
    # transform for provenance, but do not rebuild the stage or cameras.
    c.reset()
    c.check_physics_health()
    actual_pos, actual_q = c.fixture.get_world_pose()
    actual_pos, actual_q = np.asarray(actual_pos), np.asarray(actual_q)
    rot = Rotation.from_quat(actual_q[[1,2,3,0]]).as_matrix()
    intended = Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
    errors = {'cabinet_position_m':float(np.linalg.norm(actual_pos-root_position)),
              'cabinet_rotation_rad':float(Rotation.from_matrix(rot@intended.T).magnitude()),
              'target_xy_m':float(np.linalg.norm(c.pose('target')[0][:2]-block['pos_xy'])),
              'drawer_max_m':float(np.max(np.abs(np.asarray(c.fixture.get_joint_positions()))))}
    assert errors['cabinet_position_m'] < .002 and errors['cabinet_rotation_rad'] < .002, errors
    assert errors['target_xy_m'] < .002 and errors['drawer_max_m'] < .003, errors
    candidates=preflight_handle(c)
    c.switch_receipt = {'case':case,'pid':os.getpid(),'active_scene_count':1,
                        'wall_s':time.monotonic()-began,'errors':errors,
                        'cabinet_world_position':actual_pos.tolist(),'cabinet_world_quaternion_wxyz':actual_q.tolist(),
                        'target_world':c.pose('target')[0].tolist(),
                        'drawer_arm':c.drawer_arm,'object_arm':c.object_arm,'handle_preflight':candidates,'handle_roll_sign':c.handle_roll_sign,
                        'reused':['Kit','CUDA','stage','robot articulations','cabinet articulation','target rigid body','planners','five camera render products'],
                        'source_layout_sha256':effective['source_layout_sha256']}
    return c.switch_receipt



def preflight_handle(c):
    # Jaw roll +/-180 degrees describes the same two-finger pinch geometry.
    # Test the entire pull, not merely its reachable starting pose.
    yaw=Rotation.from_euler('z',c.cab['rotate_z_deg'],degrees=True).as_matrix()
    origin=np.r_[c.cab['pos_xy'],.767+.8032590483865325*c.cab['scale_z']]
    inward=yaw[:,0];outward=-inward
    h=origin+yaw@np.array([-.4574335*.22,0,.203581*.16])
    preferred=c.drawer_arm;attempts=[]
    for side in [preferred,'right' if preferred=='left' else 'left']:
        sign_order=([-1.,1.] if side=='left' and c.cab['pos_xy'][0]>0 else [1.,-1.])
        for sign in sign_order:
            began=time.monotonic();y=np.array([0.,0.,sign]);tool=np.column_stack([np.cross(y,inward),y,inward])
            q=Rotation.from_matrix(tool).as_quat();seed=c.home[side].copy();passed=True
            for idx,distance in enumerate([.07,.001]+[.001+d for d in np.linspace(.01,.12,12)]):
                goal=h+outward*distance-tool@np.array([0,0,c.r['tcp_offset_m']])
                path=c.rm.planner[c.robots[side].robot_name].plan_path(seed,goal.tolist()+[q[3],*q[:3]],c.robots[side].entity_origin_pose)
                if path['status']!='Success':passed=False;break
                seed=np.asarray(path['position'])[-1]
            attempts.append({'arm':side,'roll_sign':sign,'passed':passed,'last_waypoint':idx,'wall_s':time.monotonic()-began})
            if passed:
                c.drawer_arm=side;c.handle_roll_sign=sign;return attempts
    raise RuntimeError('No fully reachable handle pull: '+str(attempts))


def archive_runtime(c):
    """Freeze reused module sources, shared by hard link when bytes match."""
    files={}
    roots=('/autodl-fs/data/kangning/','/root/autodl-fs/kangning/',
           '/autodl-fs/data/ouziyi/workspace/robodojo/','/root/autodl-fs/ouziyi/workspace/robodojo/')
    for name,module in list(sys.modules.items()):
        p=getattr(module,'__file__',None)
        if p and p.endswith('.py') and p.startswith(roots) and Path(p).is_file():
            files[name]=(p,hashlib.sha256(Path(p).read_bytes()).hexdigest())
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    cache=c.TASK/'source/runtime_bundles';cache.mkdir(exist_ok=True)
    target=cache/(digest+'.zip')
    if not target.exists():
        with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for name,(p,sha) in sorted(files.items()):z.write(p,name.replace('.','/')+'.py')
    os.link(target,c.out/'runtime_sources.zip')
    (c.out/'runtime_sources.json').write_text(json.dumps({'bundle_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'modules':files},indent=2))


def run_case(c, case, attempt, strategy):
    began=time.monotonic()
    receipt=select_clean(c,case)
    prepare_done=time.monotonic()
    c.begin_recording(c.TASK/'attempts'/attempt)
    (c.out/'scene_switch.json').write_text(json.dumps(receipt,indent=2))
    archive_runtime(c)
    c.report.update(arm_assignment={'drawer':c.drawer_arm,'object':c.object_arm},scene_switch=receipt,home_joint_positions={side:np.asarray(q).tolist() for side,q in c.home.items()})
    c.save()
    evaluation=None;error=None
    try:
        c.tick('initial',9)
        evaluation=strategy.run_task(c)
        final_home_error={side:float(np.max(np.abs(c.rm.get_joint(c.robots[side])[0]-c.home[side]))) for side in c.robots}
        c.report['final_home_error_rad']=final_home_error
        evaluation['checks']['both_arms_home']=max(final_home_error.values())<.025
        evaluation['passed']=all(evaluation['checks'].values())
    except BaseException as exc:
        import traceback
        error={'message':repr(exc),'traceback':traceback.format_exc()}
        print(error['traceback'],flush=True)
    finally:
        c.finish_recording(evaluation,error)
    c.report.update(case_total_wall_s=time.monotonic()-began,reset_wall_s=prepare_done-began)
    c.save()
    if error:raise RuntimeError(error['message'])
    assert evaluation['passed'],evaluation
    return c.report
