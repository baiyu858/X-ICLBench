"""Launch native RoboDojo tasks with their import-time Isaac Sim extensions."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
from types import SimpleNamespace
import os
import sys
from core.common.gpu_launch import configure_single_gpu_launch
REQUIRED_EXTENSIONS = ('isaacsim.core.prims', 'omni.replicator.core', 'isaacsim.sensors.camera', 'isaacsim.replicator.behavior')

def prepare_cuda_launch(gpu, *, isolate_cuda=False):
    """Configure visibility before CUDA initialization; return physical/logical indices."""
    if not isinstance(gpu, int) or gpu < 0:
        raise ValueError('GPU must be a nonnegative physical index')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if isolate_cuda:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    else:
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    return {'physical_gpu': gpu, 'cuda_gpu': 0 if isolate_cuda else gpu, 'graphics_gpu': gpu, 'isolated_cuda': isolate_cuda, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}

def official_app_config(repo, gpu, *, extra_extensions=(), extra_kit_args='', isolate_cuda=False, graphics_gpu=None, isaaclab_root=None):
    """Build AppLauncher options without importing or starting Isaac Sim."""
    if not isinstance(gpu, int) or gpu < 0:
        raise ValueError('GPU must be a nonnegative physical index')
    extensions = tuple(dict.fromkeys((*REQUIRED_EXTENSIONS, *extra_extensions)))
    kit_args = ' '.join((f'--enable {name}' for name in extensions))
    portable_root = os.environ.get('ROBODOJO_KIT_PORTABLE_ROOT')
    cache_slot = os.environ.get('ROBODOJO_CACHE_SLOT')
    if portable_root and cache_slot:
        if not cache_slot.isdecimal():
            raise ValueError('ROBODOJO_CACHE_SLOT must be numeric')
        root = Path(portable_root)
        portable_root = str(root.parent / (root.name + '_slots') / cache_slot)
    if portable_root:
        Path(portable_root).mkdir(parents=True, exist_ok=True)
        kit_args += f' --portable-root {portable_root}'
        shared_extensions = os.environ.get('ROBODOJO_KIT_EXTENSIONS')
        if shared_extensions:
            kit_args += f' --ext-folder {shared_extensions}'
    cuda_gpu = 0 if isolate_cuda else gpu
    args = SimpleNamespace(device=f'cuda:{cuda_gpu}', kit_args=(kit_args + ' ' + extra_kit_args).strip())
    graphics_gpu = gpu if graphics_gpu is None else graphics_gpu
    configure_single_gpu_launch(args, graphics_gpu=graphics_gpu)
    if isolate_cuda:
        args.kit_args += f' --/renderer/activeGpu={graphics_gpu} --/physics/cudaDevice=0'
    sdk = Path(isaaclab_root) if isaaclab_root is not None else Path(os.environ.get('ROBODOJO_ISAACLAB_ROOT', str(Path(repo) / 'third_party/IsaacLab')))
    cpu_threads = int(os.environ.get('ROBODOJO_SIM_THREADS', '4'))
    if not 1 <= cpu_threads <= 32:
        raise ValueError('ROBODOJO_SIM_THREADS must be in [1,32]')
    return {'headless': True, 'device': args.device, 'enable_cameras': True, 'active_gpu': args.active_gpu, 'physics_gpu': args.physics_gpu, 'multi_gpu': False, 'distributed': False, 'kit_args': args.kit_args, 'experience': str(sdk / 'apps/isaaclab.python.headless.rendering.kit'), 'fast_shutdown': True, 'limit_cpu_threads': cpu_threads}

def launch_official_app(repo, gpu, *, gpu_selection=None, **kwargs):
    """Enable extensions before importing any native TaskEnv/SceneManager modules."""
    if gpu_selection is None:
        prepare_cuda_launch(gpu, isolate_cuda=kwargs.get('isolate_cuda', False))
    else:
        if gpu_selection['physical_gpu'] != gpu or not kwargs.get('isolate_cuda', False):
            raise ValueError('Resolved GPU identity requires matching physical GPU and isolated CUDA')
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_selection['cuda_visible_devices']
        kwargs['graphics_gpu'] = gpu_selection['graphics_gpu']
    if kwargs.get('isaaclab_root') is not None:
        sdk = Path(kwargs['isaaclab_root']).resolve()
        if not (sdk / 'apps/isaaclab.python.headless.rendering.kit').is_file():
            raise ValueError(f'Invalid explicit IsaacLab SDK root: {sdk}')
        source = sdk / 'source'
        sys.path[:0] = [str(path) for path in sorted(source.iterdir()) if path.is_dir()]
    from isaaclab.app import AppLauncher
    if hasattr(AppLauncher, '_SIM_APP_CFG_TYPES'):
        AppLauncher._SIM_APP_CFG_TYPES.setdefault('limit_cpu_threads', [int])
    return AppLauncher(official_app_config(repo, gpu, **kwargs)).app
