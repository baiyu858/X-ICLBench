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
    threads=int(os.environ.get('ICL001_KIT_THREADS','4'))
    if threads<1:raise ValueError('ICL001_KIT_THREADS must be positive')
    kit_args+=f' --/plugins/carb.tasking.plugin/threadCount={threads}'
    portable=os.environ.get('ROBODOJO_KIT_PORTABLE_ROOT')
    if portable:
        Path(portable).mkdir(parents=True,exist_ok=True)
        (Path(portable)/'config').mkdir(parents=True,exist_ok=True)
        kit_args+=f' --portable-root {portable} --/app/userConfigPath={portable}/config/user.config.json'
    extensions_root=os.environ.get('ROBODOJO_KIT_EXTENSIONS')
    if extensions_root:kit_args+=f' --ext-folder {extensions_root}'
    return dict(headless=True, device='cuda:0', enable_cameras=True,
                active_gpu=graphics_gpu, physics_gpu=0, multi_gpu=False,
                distributed=False, kit_args=kit_args, fast_shutdown=True,
                experience=str(repo/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit'))


def launch_app(repo, gpu, log_path, graphics_gpu=None):
    config = app_config(repo, gpu, log_path, graphics_gpu)
    os.environ.setdefault('PXR_WORK_THREAD_LIMIT',os.environ.get('ICL001_KIT_THREADS','4'))
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    mapping = dict(physical_gpu=gpu, cuda_visible_devices=str(gpu),
                   device=config['device'], active_gpu=config['active_gpu'], physics_gpu=0)
    log_path.with_name('gpu_launch.json').write_text(json.dumps(mapping, indent=2)+'\n')
    print('[ICL001 GPU CONFIG] '+json.dumps(mapping), flush=True)
    from isaaclab.app import AppLauncher
    return AppLauncher(config).app


def configure_native_asset_paths(asset_root):
    """Bind native globals before task imports can cache the default asset root.

    Some deployed RoboDojo versions compute paths without the environment
    override. Scope this fix to this process; never edit the shared checkout.
    """
    import sys
    import env.global_configs as paths
    root=Path(asset_root).resolve()
    values={'ASSETS_PATH':str(root),'OBJECTS_PATH':str(root/'Object'/paths.BENCHMARK),
            'ROBOTS_PATH':str(root/'Robots')}
    modules={}
    for name,module in list(sys.modules.items()):
        if module is None or not (name.startswith('env.') or name.startswith('utils.')):continue
        changed=[]
        for key,value in values.items():
            if hasattr(module,key):setattr(module,key,value);changed.append(key)
        if changed:modules[name]=changed
    return {'asset_root':str(root),'updated_modules':modules}
