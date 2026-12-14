"""Release obsolete task-process planners only after the previous scene closed."""
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def release_obsolete_planners(app=None):
    import torch
    from env.planner_manager.curobo_planner import CuroboPlanner
    # Called exclusively by initialize_scene after batch_resident closed and
    # dropped its previous ctx, before constructing any new environment/planner.
    torch.cuda.synchronize()
    before = dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())
    cache = getattr(app, '_icl059_verified_planner_cache', {})
    evicted_keys = []
    # Only at this documented no-scene boundary may healthy, reconstructible
    # planners be dropped. Keep them warm whenever the original GPU floor fits.
    gpu_free_before = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10).splitlines()[0])
    if cache and gpu_free_before < 12288:
        assert getattr(sys.modules['__main__'], 'ctx', 'unknown') is None, 'Never evict a planner referenced by an active scene'
        assert getattr(sys.modules['__main__'], 'app', None) is app
        evicted_keys = list(cache)
        cache.clear()
    kept_ids = {id(p) for p in getattr(app, '_icl059_verified_planner_cache', {}).values()}
    stale = [obj for obj in gc.get_objects() if type(obj) is CuroboPlanner and id(obj) not in kept_ids]
    released = 0
    for planner in stale:
        if not planner.__dict__:
            continue
        for name in ('ik_solver', 'motion_planner', 'motion_planner_batch'):
            component = getattr(planner, name, None)
            if component is not None:
                component.destroy()
        component = None
        planner.__dict__.clear()
        released += 1
    stale.clear()
    planner = None
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after = dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())
    record = dict(time=time.time(), released_obsolete_planners=released, before=before, after=after,
                  boundary='previous physical scene closed; new environment not constructed',
                  pressure_evicted_cache_keys=evicted_keys, gpu_free_before_mib=gpu_free_before,
                  gpu_free_after_mib=int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10).splitlines()[0]),
                  shared_files_changed=False, simulator_restarted=False)
    path = Path(__file__).resolve().parents[1]/'reports/scene_planner_release.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps(record)+'\n')
    print('ICL059_OLD_PLANNERS_RELEASED', json.dumps(record), flush=True)
    return record


def install_planner_cache(app):
    """Reuse a planner only when its complete construction contract is equal."""
    from env.robot_manager.robot_manager import RobotManager
    if not hasattr(app, '_icl059_verified_planner_cache'):
        app._icl059_verified_planner_cache = {}
        app._icl059_planner_cache_stats = dict(hits=0, created=0)
    original = getattr(RobotManager, '_icl059_original_setup_planner', RobotManager._setup_planner)
    RobotManager._icl059_original_setup_planner = original

    def setup(manager, robot):
        if robot.robot_type != 'arm':
            return original(manager, robot)
        path = Path(manager.planner_override_path or robot.curobo_yml_path)
        contract = dict(yml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        active_joints=list(robot.arm_joints_name), dt=float(manager.dt),
                        compute_device=str(manager.planner_device),
                        table_height=float(manager.support_surface_z_m-robot.entity_origin_pose[2]),
                        scene_model=str(manager.planner_scene_model))
        key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        cache = app._icl059_verified_planner_cache
        if key in cache:
            manager.planner[robot.robot_name] = cache[key]
            manager.ik_solver[robot.robot_name] = cache[key]
            app._icl059_planner_cache_stats['hits'] += 1
            print('ICL059_PLANNER_CACHE_HIT', key, flush=True)
            return
        original(manager, robot)
        cache[key] = manager.planner[robot.robot_name]
        app._icl059_planner_cache_stats['created'] += 1
        print('ICL059_PLANNER_CACHE_CREATE', key, json.dumps(contract), flush=True)

    RobotManager._setup_planner = setup
