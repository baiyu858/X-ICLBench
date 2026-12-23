"""T04 launch mapping verified by the 2026-10-24 GPU 1 baseline logs.

CUDA is isolated to logical 0; Kit graphics enumeration remains separate.
Graphics defaults to the requested physical index for this server; override
explicitly if the Vulkan device table uses a different order.
"""
import json
import os
from pathlib import Path


def app_config(repo, gpu, log_path, graphics_gpu=None):
    graphics_gpu = gpu if graphics_gpu is None else graphics_gpu
    if gpu < 0 or graphics_gpu < 0:
        raise ValueError('GPU indices must be nonnegative')
    extensions = ('isaacsim.core.prims', 'omni.replicator.core',
                  'isaacsim.sensors.camera', 'isaacsim.replicator.behavior')
    kit_args = ' '.join(f'--enable {name}' for name in extensions)
    kit_args += (f' --/log/file={log_path} --/renderer/activeGpu={graphics_gpu}'
                 ' --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false'
                 ' --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1')
    return dict(headless=True, device='cuda:0', enable_cameras=True,
                active_gpu=graphics_gpu, physics_gpu=0, multi_gpu=False,
                distributed=False, kit_args=kit_args, fast_shutdown=True,
                experience=str(repo/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit'))


def launch_app(repo, gpu, log_path, graphics_gpu=None):
    portable_base = os.environ.get('ICL010_RUNTIME_ROOT') or os.environ.get('ROBODOJO_KIT_PORTABLE_ROOT')
    runtime_root = log_path.parent / 'kit-runtime'
    local_base = Path(portable_base).expanduser().resolve() if portable_base else runtime_root
    runtime_root.mkdir(parents=True,exist_ok=True)
    local_log=runtime_root/'kit.log'
    if not log_path.exists():log_path.symlink_to(local_log)
    config = app_config(repo, gpu, local_log, graphics_gpu)
    for variable,folder in [('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data')]:
        directory=runtime_root/folder
        if folder=='cache':
            # Collection is serialized per GPU; reuse only task-owned compiled caches.
            shared_cache=local_base/f'cache_gpu{gpu}'
            shared_cache.mkdir(parents=True,exist_ok=True)
            if not directory.exists():directory.symlink_to(shared_cache.resolve(),target_is_directory=True)
        else:directory.mkdir(exist_ok=True)
        os.environ[variable]=str(directory)
    # SimulationApp recognizes the separate --portable-root token and avoids the shared Kit tree.
    config['kit_args']+=f' --portable-root {runtime_root} --/app/userConfigPath={runtime_root}/config/user.config.json'

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    mapping = dict(physical_gpu=gpu, cuda_visible_devices=str(gpu),
                   device=config['device'], active_gpu=config['active_gpu'], physics_gpu=0,portable_root=str(runtime_root))
    log_path.with_name('gpu_launch.json').write_text(json.dumps(mapping, indent=2)+'\n')
    print('[T04 GPU CONFIG] '+json.dumps(mapping), flush=True)
    from isaaclab.app import AppLauncher
    return AppLauncher(config).app
