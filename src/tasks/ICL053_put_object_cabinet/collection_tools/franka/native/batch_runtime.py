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
    importlib.invalidate_caches()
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
    c.free_joint_speed=1.25;c.contact_joint_speed=1.0
    began = time.monotonic()
    path = c.TASK/'inputs/franka'/case/'effective_scene.json'
    effective = json.loads(path.read_text())
    adjustment_file=c.TASK/'configs/layout_adjustments.json'
    adjustment=json.loads(adjustment_file.read_text()).get(case) if adjustment_file.exists() else None
    if adjustment:
        if adjustment.get('object')=='cabinet' and abs(float(adjustment['rotate_z_delta_deg']))<=5:
            effective['original_cabinet']=copy.deepcopy(effective['cabinet'])
            effective['cabinet']['rotate_z_deg']+=float(adjustment['rotate_z_delta_deg'])
            effective['runtime_source_scene_config']['objects']['cabinet']['rotate_z_deg']=effective['cabinet']['rotate_z_deg']
        elif adjustment.get('object')=='target' and np.linalg.norm(adjustment['pos_xy_delta_m'])<=.020001:
            block=effective['runtime_source_scene_config']['objects']['block']
            effective['original_block']=copy.deepcopy(block)
            block['pos_xy']=(np.asarray(block['pos_xy'])+adjustment['pos_xy_delta_m']).tolist()
        else:raise RuntimeError('Unsupported minor layout adjustment')
        effective['layout_adjustment']=copy.deepcopy(adjustment)
        effective['layout_fidelity']='user_authorized_minor_pose_adjustment'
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
    c.drawer_arm = 'left' if cabinet['pos_xy'][0] < 0 or case=='clean/ICL053_episode_020' else 'right'
    c.object_arm = 'left' if block['pos_xy'][0]<0 else 'right'
    if case in ('clean/ICL053_episode_009', 'clean/ICL053_episode_011'):
        c.object_arm = c.drawer_arm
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
                        'layout_adjustment':effective.get('layout_adjustment'),
                        'cabinet_planning':c.cabinet_planning_receipt,
                        'pose_reference':'adjusted effective layout' if adjustment else 'original source layout',
                        'drawer_arm':c.drawer_arm,'object_arm':c.object_arm,'handle_preflight':candidates,'handle_roll_sign':c.handle_roll_sign,
                        'reused':['Kit','CUDA','stage','robot articulations','cabinet articulation','target rigid body','planners','five camera render products'],
                        'source_layout_sha256':effective['source_layout_sha256']}
    return c.switch_receipt



def preflight_handle(c):
    collision=load_module(Path(__file__).with_name('cabinet_planning.py'),'icl053_cabinet_planning')
    collision.update(c)
    helper=load_module(Path(__file__).with_name('drawer_opening.py'),'icl053_drawer_opening')
    return helper.prepare(c)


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
    import faulthandler
    faulthandler.cancel_dump_traceback_later();faulthandler.enable(all_threads=True)
    diagnostics=load_module(Path(__file__).with_name('worker_exit_diagnostics.py'),'icl053_exit_diagnostics')
    diagnostics.install(c.RUNTIME)
    began=time.monotonic()
    if case.startswith('clean/'):
        receipt=select_clean(c,case)
    elif case.startswith('hard/'):
        hard=load_module(Path(__file__).with_name('hard_runtime_pool.py'),'icl053_hard_pool')
        receipt=hard.select_hard(c,case,preflight_handle)
    else:
        raise ValueError('Unknown ICL053 split: '+case)
    receipt['cabinet_planning']=c.cabinet_planning_receipt
    if hasattr(strategy,'configure'):
        strategy.configure(c)
    receipt.update(drawer_arm=c.drawer_arm,object_arm=c.object_arm,strategy_module=Path(strategy.__file__).name,
                   motion_speeds_rad_s={'free':getattr(c,'free_joint_speed',1.25),'contact':getattr(c,'contact_joint_speed',1.0)})
    prepare_done=time.monotonic()
    c.begin_recording(c.TASK/'attempts'/attempt)
    (c.out/'scene_switch.json').write_text(json.dumps(receipt,indent=2))
    archive_runtime(c)
    recording_ready=time.monotonic()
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
    c.report.update(case_total_wall_s=time.monotonic()-began,reset_wall_s=prepare_done-began,
                    preparation_timing_s={'switch_and_preflight':prepare_done-began,
                                          'recorders_warmup_and_provenance':recording_ready-prepare_done})
    c.save()
    if error:raise RuntimeError(error['message'])
    assert evaluation['passed'],evaluation
    return c.report
