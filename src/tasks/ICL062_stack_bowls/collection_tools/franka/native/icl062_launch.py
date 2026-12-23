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
    threads=int(os.environ.get('ICL062_KIT_THREADS','8'))
    portable=Path(os.environ['ROBODOJO_KIT_PORTABLE_ROOT']);portable.mkdir(parents=True,exist_ok=True)
    (portable/'config').mkdir(exist_ok=True)
    kit_args+=f' --/plugins/carb.tasking.plugin/threadCount={threads} --portable-root {portable} --/app/userConfigPath={portable}/config/user.config.json'
    extensions=os.environ.get('ROBODOJO_KIT_EXTENSIONS')
    if extensions:kit_args+=f' --ext-folder {extensions}'
    return dict(headless=True, device='cuda:0', enable_cameras=True,
                active_gpu=graphics_gpu, physics_gpu=0, multi_gpu=False,
                distributed=False, kit_args=kit_args, fast_shutdown=True,
                experience=str(repo/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit'))


def launch_app(repo, gpu, log_path, graphics_gpu=None):
    os.environ.setdefault('PXR_WORK_THREAD_LIMIT','8')
    config = app_config(repo, gpu, log_path, graphics_gpu)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    mapping = dict(physical_gpu=gpu, cuda_visible_devices=str(gpu),
                   device=config['device'], active_gpu=config['active_gpu'], physics_gpu=0)
    log_path.with_name('gpu_launch.json').write_text(json.dumps(mapping, indent=2)+'\n')
    print('[ICL062 GPU CONFIG] '+json.dumps(mapping), flush=True)
    from isaaclab.app import AppLauncher
    return AppLauncher(config).app
