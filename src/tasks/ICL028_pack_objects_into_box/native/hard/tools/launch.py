"""Resource-gated, frozen-source worker with task-only writable filesystem."""
from xiclbench.paths import expand_path
from pathlib import Path
import argparse, datetime, fcntl, hashlib, json, os, shutil, signal, subprocess, time
from preflight import check
from gpu_probe import gpu_free_mib, ResourceUnavailable
from cuda_health import probe as cuda_health_probe
ROOT = Path(__file__).resolve().parents[3]
PYTHON = expand_path('${ROBODOJO_PYTHON}')

def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def host_available_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024 ** 2
    raise RuntimeError('Cannot determine host available RAM')

def process_tree_rss_kib(pid):
    total = 0
    pending = [pid]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            for line in Path(f'/proc/{current}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    total += int(line.split()[1])
            pending.extend(map(int, Path(f'/proc/{current}/task/{current}/children').read_text().split()))
        except (OSError, ValueError):
            continue
    return total

def reserve_startup(gpu, slot, policy):
    """Serialize admissions and reserve RAM not yet reflected in startup RSS."""
    directory = ROOT / 'cache/admissions'
    directory.mkdir(exist_ok=True)
    with (ROOT / 'cache/admission.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        pending_gib = 0.0
        same_gpu_pending = 0.0
        active = []
        for path in directory.glob('*.json'):
            try:
                row = json.loads(path.read_text())
                pid = int(row['pid'])
                argv = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\x00')
                if str(ROOT / 'tools/launch.py') not in argv:
                    raise ProcessLookupError()
                rss = process_tree_rss_kib(pid) / 1024 ** 2
                pending_gib += max(0.0, float(row['host_budget_gib']) - rss)
                if row['gpu'] == gpu and rss < 2:
                    same_gpu_pending += row['gpu_budget_mib']
                active.append(row)
            except (OSError, ValueError, KeyError, ProcessLookupError):
                path.unlink(missing_ok=True)
        if len({row['gpu'] for row in active} | {gpu}) > 4:
            raise RuntimeError('More than four physical GPUs requested')
        available = host_available_gib()
        free = gpu_free_mib(gpu)
        if available - pending_gib < policy['host_reserve_gib'] + policy['worker_host_budget_gib']:
            raise ResourceUnavailable(f'Waiting for host RAM reservations: available={available:.1f}, pending={pending_gib:.1f}GiB')
        if free - same_gpu_pending < policy['gpu_reserve_mib'] + policy['worker_budget_mib']:
            raise ResourceUnavailable(f'Waiting for GPU{gpu} startup reservation')
        path = directory / f'{os.getpid()}.json'
        save(path, {'pid': os.getpid(), 'gpu': gpu, 'slot': slot, 'host_budget_gib': policy['worker_host_budget_gib'], 'gpu_budget_mib': policy['worker_budget_mib'], 'at': now()})
        return path

def source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('src', 'tools', 'configs', 'assets', 'automation', 'runtime/shared_runtime', 'runtime/RoboDojo') for p in (ROOT / folder).rglob('*') if not p.is_symlink() and p.is_file() and (p.suffix in (('.py', '.sh') if folder == 'automation' else ('.py', '.json', '.usd', '.yml', '.yaml', '.sh')))}

def task_hashes(hashes=None):
    hashes = source_hashes() if hashes is None else hashes
    return {key: value for key, value in hashes.items() if key.startswith(('src/', 'assets/', 'runtime/')) or key in ('configs/task_spec.json', 'configs/planning_profile.json', 'configs/gripper_open_envelope.json', 'configs/motion_profile.json', 'configs/hard_clutter_pool.json', 'configs/hard_batch_plan.json', 'configs/asset_physics.json', 'configs/readonly_asset_mirrors.json', 'tools/scene.py')}

def readonly_asset_mirrors(frozen):
    """Snapshot byte-identical assets, then bind them at their original paths."""
    config = ROOT / 'configs/readonly_asset_mirrors.json'
    if not config.exists():
        return []
    spec = json.loads(config.read_text())
    bindings = []
    approved = Path(expand_path('${ROBODOJO_ASSET_ROOT}'))
    for index, entry in enumerate(spec['mirrors']):
        source = (ROOT / entry['local']).resolve()
        source.relative_to(ROOT)
        target = Path(entry['original'])
        if '..' in target.parts:
            raise ValueError('Parent traversal in asset mirror target')
        target.relative_to(approved)
        destination = frozen / 'readonly_assets' / str(index)
        destination.mkdir(parents=True)
        for name, digest in entry['files'].items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid asset mirror filename')
            original = (source / relative).resolve()
            original.relative_to(source)
            copy = destination / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, copy)
            if hashlib.sha256(copy.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Asset mirror checksum differs: ' + name)
        bind_source = destination
        if entry.get('file_target'):
            if len(entry['files']) != 1:
                raise ValueError('A file mirror requires exactly one frozen file')
            bind_source = destination / next(iter(entry['files']))
        bindings += ['--ro-bind', str(bind_source), str(target), '--ro-bind', str(source), str(source)]
    if spec.get('namespace_listing'):
        nas = Path('/nas')
        leaves = {Path(e['original']).relative_to(nas): e for e in spec['mirrors']}
        parents = {p.relative_to(nas) for leaf in leaves for p in (nas / leaf).parents if p == nas or nas in p.parents}
        listing = {Path(k): v for k, v in spec['namespace_listing'].items()}
        if set(listing) != parents:
            raise ValueError('Asset namespace parent listing is incomplete')
        backing = frozen / 'readonly_nas_backing'
        front = frozen / 'readonly_nas_front'
        backing.mkdir()
        front.mkdir()
        for parent in sorted(parents, key=lambda p: (len(p.parts), str(p))):
            directory = front / parent
            directory.mkdir(parents=True, exist_ok=True)
            for name in listing[parent]:
                if name in ('.', '..') or Path(name).name != name:
                    raise ValueError('Invalid NAS namespace entry')
                relative = parent / name
                destination = front / relative
                if relative in parents:
                    destination.mkdir(exist_ok=True)
                elif relative in leaves:
                    if leaves[relative].get('file_target'):
                        destination.touch()
                    else:
                        destination.mkdir(exist_ok=True)
                else:
                    destination.symlink_to(backing / relative)
        for relative in leaves:
            if not (front / relative).exists():
                raise ValueError('Asset mirror missing from namespace listing')
        bindings = ['--ro-bind', '/nas', str(backing), '--ro-bind', str(front), '/nas', *bindings]
    bindings += ['--ro-bind', str(frozen / 'readonly_assets'), str(frozen / 'readonly_assets')]
    return bindings

def acceptance(result, exit_info):
    return bool(exit_info.get('process_exit_code') == 0 and result.get('success') and result.get('complete_task') and result.get('task_reward_passed') and result.get('strict_success', {}).get('success') and result.get('modalities', {}).get('passed'))

def request_metadata(launch):
    command = launch.get('command', [])

    def value(flag, default=None):
        try:
            return command[command.index(flag) + 1]
        except (ValueError, IndexError):
            return default
    order = launch.get('object_order')
    if not order and '--object-order' in command:
        order = ['explicit_order_present']
    return {'mode': launch.get('mode', value('--mode')), 'max_objects': int(launch.get('max_objects', value('--max-objects', 5))), 'object_order': order}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--slot', type=int, default=0)
    parser.add_argument('--seed', type=int, default=28000)
    parser.add_argument('--profile', choices=['hard'], default='hard')
    parser.add_argument('--mode', choices=['smoke', 'expert', 'replay'], default='smoke')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay-source', type=Path)
    parser.add_argument('--max-objects', type=int, default=5)
    parser.add_argument('--episode-index', type=int, required=True)
    parser.add_argument('--object-order', nargs='+')
    parser.add_argument('--timeout', type=int, default=2400)
    a = parser.parse_args()
    policy = json.loads((ROOT / 'configs/collection_policy.json').read_text())
    if len(set(policy['gpus'])) > 4 or a.gpu not in policy['gpus']:
        raise ValueError('GPU outside maximum four physical cards')
    if not 0 <= a.slot < policy['max_workers_per_gpu']:
        raise ValueError('Unvalidated worker slot')
    health = cuda_health_probe()
    if not health.get('passed'):
        raise ResourceUnavailable('CUDA driver unavailable before simulation admission: ' + json.dumps(health))
    lock = (ROOT / 'cache' / f'gpu{a.gpu}_slot{a.slot}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    free = gpu_free_mib(a.gpu)
    available = host_available_gib()
    disk = shutil.disk_usage(ROOT).free / 1024 ** 3
    if free < policy['worker_budget_mib'] + policy['gpu_reserve_mib']:
        raise ResourceUnavailable(f'GPU{a.gpu}: insufficient memory ({free}MiB)')
    if available < policy['host_reserve_gib'] + policy['worker_host_budget_gib']:
        raise ResourceUnavailable(f'Insufficient host RAM: {available:.2f}GiB')
    if disk < policy['disk_reserve_gib'] + 3:
        raise ResourceUnavailable('Insufficient disk reserve')
    reservation = reserve_startup(a.gpu, a.slot, policy)
    output = a.output or ROOT / 'reports' / f"{a.mode}_hard_seed{a.seed}_gpu{a.gpu}_slot{a.slot}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    output = output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    check(output / 'reuse_preflight.json', stage=a.mode)
    apps = []
    hashes = source_hashes()
    save(output / 'executed_source_sha256.json', hashes)
    frozen = output / 'executed_sources'
    frozen.mkdir()
    for folder in ('src', 'tools', 'configs', 'assets', 'runtime/shared_runtime', 'runtime/RoboDojo'):
        dst = frozen / folder
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / folder, dst, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (frozen / 'automation').mkdir()
    for path in (ROOT / 'automation').iterdir():
        if path.suffix in ('.py', '.sh'):
            shutil.copyfile(path, frozen / 'automation' / path.name)
    kit_name = f'kit_worker_gpu{a.gpu}_slot{a.slot}'
    kit_root = ROOT / 'runtime' / kit_name
    kit_root.mkdir(exist_ok=True)
    (frozen / 'runtime' / kit_name).symlink_to(kit_root, target_is_directory=True)
    worker_cache = ROOT / 'cache' / f'gpu{a.gpu}_slot{a.slot}'
    worker_cache.mkdir(exist_ok=True)
    worker_tmp = worker_cache / 'tmp'
    worker_tmp.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', SETUPTOOLS_SCM_PRETEND_VERSION='0.0.0', TMPDIR=str(worker_tmp), ICL030_LOG_DIR=str(output / 'isaaclab_logs'), ROBODOJO_ASSET_ROOT=expand_path('${ROBODOJO_ASSET_ROOT}'), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='2')
    graphics_override = policy.get('graphics_gpu_overrides', {}).get(str(a.gpu))
    if graphics_override is not None:
        env['ROBODOJO_GRAPHICS_GPU'] = str(graphics_override)
    for key in ('OMNI_KIT_CACHE_PATH', 'OMNI_KIT_DATA_PATH', 'ISAACSIM_CACHE_DIR', 'CARB_APP_CACHE_PATH', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TRITON_CACHE_DIR', 'NUMBA_CACHE_DIR', 'TORCH_HOME', 'MPLCONFIGDIR', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_CONFIG_HOME', 'OPTIX_CACHE_PATH'):
        folder = worker_cache / key.lower()
        folder.mkdir(exist_ok=True)
        env[key] = str(folder)
    lab = frozen / 'runtime/RoboDojo/third_party/IsaacLab/source'
    env['PYTHONPATH'] = ':'.join([str(frozen / 'src'), str(frozen / 'runtime'), str(frozen / 'runtime/RoboDojo')] + [str(lab / name) for name in ('isaaclab', 'isaaclab_assets', 'isaaclab_tasks', 'isaaclab_rl', 'isaaclab_mimic')])
    material_bindings = readonly_asset_mirrors(frozen)
    material_bindings += ['--ro-bind', str(ROOT / 'cache/hard_distractors'), str(ROOT / 'cache/hard_distractors')]
    command = ['bwrap', '--die-with-parent', '--ro-bind', '/', '/', '--bind', str(ROOT), str(ROOT), '--bind', str(worker_tmp), '/tmp', '--dev-bind', '/dev', '/dev', '--proc', '/proc', *material_bindings, '--chdir', str(ROOT), PYTHON, '-B', '-u', str(frozen / 'tools/scene.py'), '--gpu', str(a.gpu), '--slot', str(a.slot), '--seed', str(a.seed), '--profile', a.profile, '--mode', a.mode, '--output', str(output), '--max-objects', str(a.max_objects)]
    command += ['--episode-index', str(a.episode_index)]
    if a.replay_source:
        source = a.replay_source.resolve()
        source.relative_to(ROOT)
        original = json.loads((source / 'executed_source_sha256.json').read_text())
        if task_hashes(hashes) != task_hashes(original):
            raise RuntimeError('Replay physics/controller/assets differ from recorded source')
        command += ['--replay-source', str(source)]
    if a.object_order:
        command += ['--object-order', *a.object_order]
    save(output / 'launch.json', {'at': now(), 'command': command, 'physical_gpu': a.gpu, 'slot': a.slot, 'seed': a.seed, 'free_gpu_mib': free, 'available_host_gib': available, 'disk_free_gib': disk, 'existing_gpu_pids': apps, 'mode': a.mode, 'max_objects': a.max_objects, 'object_order': a.object_order, 'filesystem_isolation': 'read-only /; task root and task-backed /tmp writable', 'write_root': str(ROOT)})
    print('RUN_ROOT=' + str(output), flush=True)
    timed_out = False
    interrupt = None
    render_failed_since = None
    termination_reason = None
    start = time.monotonic()
    peak_rss = 0
    minimum_gpu_free = free
    with (output / 'run.log').open('x') as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        save(output / 'process.json', {'launcher_pid': os.getpid(), 'child_pid': child.pid, 'process_group': child.pid, 'started_at': now()})

        def stop(signum, _frame):
            nonlocal interrupt
            interrupt = signum
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        while child.poll() is None:
            elapsed = time.monotonic() - start
            with (output / 'run.log').open('rb') as probe_log:
                probe_log.seek(max(0, (output / 'run.log').stat().st_size - 262144))
                tail = probe_log.read()
                renderer_failed = b'Failed to create the raytracing pipeline' in tail
                memory_failed = any((marker in tail.lower() for marker in (b'error_out_of_device_memory', b'out of gpu memory', b'cuda out of memory')))
            if memory_failed:
                termination_reason = 'gpu_out_of_memory'
            if renderer_failed and render_failed_since is None:
                render_failed_since = time.monotonic()
            captured_frames = output / 'video_frames.jsonl'
            if render_failed_since is not None and time.monotonic() - render_failed_since > 60 and (not captured_frames.exists() or captured_frames.stat().st_size == 0):
                termination_reason = 'raytracing_pipeline_creation_failed'
            if elapsed > a.timeout or interrupt or termination_reason:
                timed_out = elapsed > a.timeout
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                break
            try:
                peak_rss = max(peak_rss, process_tree_rss_kib(child.pid))
                minimum_gpu_free = min(minimum_gpu_free, gpu_free_mib(a.gpu))
            except (OSError, subprocess.SubprocessError, ResourceUnavailable):
                pass
            save(output / 'worker_heartbeat.json', {'at': now(), 'elapsed_s': elapsed, 'child_pid': child.pid, 'peak_launcher_child_rss_kib': peak_rss, 'minimum_device_free_mib': minimum_gpu_free, 'running': True})
            time.sleep(5)
    result = json.loads((output / 'result.json').read_text()) if (output / 'result.json').exists() else {'success': False, 'error': 'missing_result'}
    info = {'process_exit_code': child.returncode, 'timed_out': timed_out, 'interrupted': interrupt, 'termination_reason': termination_reason, 'elapsed_s': time.monotonic() - start}
    accepted = acceptance(result, info)
    result['accepted_episode'] = accepted
    passed = result.get('scene_smoke_passed') if a.mode == 'smoke' else result.get('success') or result.get('diagnostic_manipulation_passed')
    code = child.returncode or (0 if passed else 1)
    info.update(exit_code=code, validation_passed=bool(passed), accepted=accepted)
    save(output / 'result.json', result)
    save(output / 'exit_code.json', info)
    save(output / 'worker_heartbeat.json', {'at': now(), 'elapsed_s': info['elapsed_s'], 'running': False, 'process_exit_code': child.returncode, 'accepted': accepted, 'peak_launcher_child_rss_kib': peak_rss, 'minimum_device_free_mib': minimum_gpu_free})
    print('EXIT_CODE=' + str(code), flush=True)
    reservation.unlink(missing_ok=True)
    return code
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except ResourceUnavailable as error:
        print('RESOURCE_WAIT: ' + str(error), flush=True)
        raise SystemExit(75)
