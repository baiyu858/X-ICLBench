"""Single-GPU, bounded subprocess with only the task directory writable."""
from xiclbench.paths import expand_path
from pathlib import Path
import argparse, datetime, json, os, signal, subprocess, time, hashlib, shutil
from preflight import check
from native_cache import cache_binds
from runtime_health import monitor_process
ROOT = Path(__file__).resolve().parents[2]
PYTHON = expand_path('${ROBODOJO_PYTHON}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=4)
    p.add_argument('--seed', type=int, default=3000)
    p.add_argument('--mode', choices=['smoke', 'expert', 'replay'], default='smoke')
    p.add_argument('--profile', choices=['clean', 'hard'], default='clean')
    p.add_argument('--replay-source', type=Path)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--output', type=Path)
    p.add_argument('--max-objects', type=int, default=7)
    p.add_argument('--episode-index', type=int)
    p.add_argument('--physics-spec', type=Path)
    p.add_argument('--object-order', nargs='+', choices=['cat0_0', 'cat0_1', 'cat0_2', 'cat1_0', 'cat1_1', 'cat2_0', 'cat2_1'])
    p.add_argument('--allow-shared-debug', action='store_true')
    a = p.parse_args()
    policy_file = ROOT / 'configs/collection_policy.json'
    if policy_file.exists():
        policy = json.loads(policy_file.read_text())
        if a.profile not in policy['profiles']:
            raise ValueError('Hard collection paused pending user definition')
        if a.gpu not in policy['gpus']:
            raise ValueError('GPU outside current four-card policy')
    if a.replay_source and a.physics_spec is None:
        a.physics_spec = a.replay_source.resolve() / 'executed_sources/configs/asset_physics.json'
    run = a.output or ROOT / 'reports' / f"{a.mode}_{a.profile}_{a.seed}_gpu{a.gpu}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run = run.resolve()
    run.relative_to(ROOT)
    run.mkdir(parents=True, exist_ok=False)
    check(run / 'reuse_preflight.json')
    apps = subprocess.check_output(['nvidia-smi', '-i', str(a.gpu), '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    if apps:
        existing = subprocess.check_output(['ps', '-p', ','.join(apps.split()), '-o', 'pid,user,args'], text=True)
    free = int(subprocess.check_output(['nvidia-smi', '-i', str(a.gpu), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
    if free < 12288:
        raise RuntimeError('Need at least 12 GiB free')
    import fcntl
    lock = (ROOT / 'cache' / f'gpu{a.gpu}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    e = os.environ.copy()
    e.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', SETUPTOOLS_SCM_PRETEND_VERSION='0.0.0', TMPDIR=str(ROOT / 'cache/tmp'), ICL030_LOG_DIR=str(run / 'isaaclab_logs'), ROBODOJO_ASSET_ROOT=expand_path('${ROBODOJO_ASSET_ROOT}'))
    e.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='2')
    cache_root = ROOT / 'cache' / f'gpu{a.gpu}'
    for key in ('OMNI_KIT_CACHE_PATH', 'OMNI_KIT_DATA_PATH', 'ISAACSIM_CACHE_DIR', 'CARB_APP_CACHE_PATH', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TRITON_CACHE_DIR', 'NUMBA_CACHE_DIR', 'TORCH_HOME', 'MPLCONFIGDIR', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_CONFIG_HOME'):
        path = cache_root / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        e[key] = str(path)
    optix = cache_root / 'optix'
    optix.mkdir(exist_ok=True)
    e['OPTIX_CACHE_PATH'] = str(optix)
    frozen = run / 'executed_sources'
    frozen.mkdir()
    hashes = {}
    for folder in ('src', 'tools', 'configs'):
        shutil.copytree(ROOT / folder, frozen / folder, ignore=shutil.ignore_patterns('__pycache__'))
        for source in (ROOT / folder).rglob('*'):
            if source.is_file():
                hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    if a.physics_spec:
        source = a.physics_spec.resolve()
        source.relative_to(ROOT)
        data = source.read_bytes()
        json.loads(data)
        (frozen / 'configs/asset_physics.json').write_bytes(data)
        hashes['configs/asset_physics.json'] = hashlib.sha256(data).hexdigest()
    write_hashes = run / 'executed_source_sha256.json'
    write_hashes.write_text(json.dumps(hashes, indent=2) + '\n')
    provenance = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for folder in (ROOT / 'runtime/shared_runtime', ROOT / 'runtime/RoboDojo', ROOT / 'assets') for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.usd', '.yml')}
    (run / 'runtime_asset_sha256.json').write_text(json.dumps(provenance, indent=2) + '\n')
    shutil.copytree(ROOT / 'assets', frozen / 'assets', symlinks=True)
    (frozen / 'runtime').mkdir()
    for folder in ('shared_runtime', 'RoboDojo'):
        shutil.copytree(ROOT / 'runtime' / folder, frozen / 'runtime' / folder, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    (frozen / 'runtime' / f'kit_gpu{a.gpu}').symlink_to(ROOT / 'runtime' / f'kit_gpu{a.gpu}', target_is_directory=True)
    lab = frozen / 'runtime/RoboDojo/third_party/IsaacLab/source'
    e['PYTHONPATH'] = ':'.join([str(frozen / 'src'), str(frozen / 'runtime'), str(frozen / 'runtime/RoboDojo')] + [str(lab / n) for n in ('isaaclab', 'isaaclab_assets', 'isaaclab_tasks', 'isaaclab_rl', 'isaaclab_mimic')])
    command = ['bwrap', '--die-with-parent', '--ro-bind', '/', '/', '--bind', str(ROOT), str(ROOT), '--bind', str(ROOT / 'cache/tmp'), '/tmp', '--dev-bind', '/dev', '/dev', '--proc', '/proc', *cache_binds(ROOT), '--chdir', str(ROOT), PYTHON, '-B', '-u', str(frozen / 'tools/scene.py'), '--gpu', str(a.gpu), '--seed', str(a.seed), '--profile', a.profile, '--mode', a.mode, '--output', str(run), '--max-objects', str(a.max_objects)]
    if a.episode_index is not None:
        command += ['--episode-index', str(a.episode_index)]
    if a.replay_source:
        command += ['--replay-source', str(a.replay_source.resolve())]
    if a.object_order:
        command += ['--object-order', *a.object_order]
    (run / 'launch.json').write_text(json.dumps({'command': command, 'gpu': a.gpu, 'free_memory_mib': free, 'shared_debug': a.allow_shared_debug, 'shared_gpu_authorized': True, 'existing_compute_pids': apps.split(), 'cache_root': str(cache_root), 'write_root': str(ROOT), 'filesystem_isolation': 'read-only /; only task root and task-backed /tmp writable'}, indent=2) + '\n')
    print('RUN_ROOT=' + str(run), flush=True)
    with (run / 'run.log').open('x') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=e, start_new_session=True)
        (run / 'process.json').write_text(json.dumps({'supervisor_pid': os.getpid(), 'child_pid': child.pid}) + '\n')
        try:
            monitor_process(child, run / 'run.log', a.timeout)
        except BaseException as exc:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            (run / 'exit_code.json').write_text(json.dumps({'process_exit_code': child.returncode, 'accepted': False, 'interrupted': True, 'termination_reason': type(exc).__name__ + ': ' + str(exc)}) + '\n')
            raise
    result = json.loads((run / 'result.json').read_text()) if (run / 'result.json').exists() else {}
    passed = bool(result.get('scene_smoke_passed') if a.mode == 'smoke' else result.get('success'))
    if a.mode == 'expert' and result.get('diagnostic_manipulation_passed'):
        passed = True
    code = child.returncode or (0 if passed else 1)
    result['accepted_episode'] = bool(code == 0 and result.get('success') and result.get('complete_task'))
    (run / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    (run / 'exit_code.json').write_text(json.dumps({'process_exit_code': child.returncode, 'validation_passed': passed, 'exit_code': code, 'accepted': bool(code == 0 and result.get('success') and result.get('complete_task'))}) + '\n')
    print('EXIT_CODE=' + str(code), flush=True)
    return code
if __name__ == '__main__':
    raise SystemExit(main())
