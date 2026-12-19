"""Use T12's explicit single-GPU SimulationApp configuration for T1."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, _public_path('${XICLBENCH_TASK_PACKAGES}'))
import json

def configure_single_gpu_launch(args, *, graphics_gpu=None):
    device = str(args.device)
    if device == 'cuda':
        gpu = 0
    elif device.startswith('cuda:'):
        gpu = int(device.split(':', 1)[1])
    else:
        raise ValueError('T1 recorded expert collection requires --device cuda:N')
    if gpu < 0:
        raise ValueError('GPU index must be nonnegative')
    args.multi_gpu = False
    args.distributed = False
    args.active_gpu = gpu if graphics_gpu is None else graphics_gpu
    args.physics_gpu = gpu
    kit_args = args.kit_args or ''
    # Headless collection does not need extension hot reload.
    for setting in ('--/renderer/multiGpu/enabled=false', '--/renderer/multiGpu/autoEnable=false',
                    '--/renderer/multiGpu/maxGpuCount=1', '--/app/extensions/fsWatcherEnabled=false'):
        kit_args = (kit_args + ' ' + setting).strip()
    args.kit_args = kit_args
    result = {'device': device, 'active_gpu': args.active_gpu, 'physics_gpu': gpu, 'multi_gpu': False, 'distributed': False, 'renderer_auto_enable': False}
    print('[T1 GPU CONFIG] ' + json.dumps(result), flush=True)
    return result

def verify_runtime_gpu_devices(task, expected_device, output_dir):
    from pathlib import Path
    planners = {name: str(planner.device_cfg.device) for (name, planner) in task.robot_manager.planner.items()}
    capture = {f'{camera_id}/{annotator}': str(buffer.device) for (camera_id, buffers) in task.capture_manager._output_buffers.items() for (annotator, buffer) in buffers.items()}
    errors = [name for (name, device) in {**planners, **capture}.items() if device != expected_device]
    if not planners or not capture:
        errors.append('missing planner or camera GPU buffers')
    result = {'expected_device': expected_device, 'planner_devices': planners, 'camera_buffer_devices': capture, 'passed': not errors, 'errors': errors}
    (Path(output_dir) / 'gpu_devices.json').write_text(json.dumps(result, indent=2) + '\n')
    print('[T1 GPU RUNTIME] ' + json.dumps(result), flush=True)
    if errors:
        raise RuntimeError(f'T1 GPU selection mismatch: {result}')
    return result

def select_runtime_cuda_device(device):
    import torch
    import warp as wp
    index = int(device.split(':', 1)[1]) if ':' in device else 0
    torch.cuda.set_device(index)
    wp.set_device(f'cuda:{index}')
    return {'torch_current_device': torch.cuda.current_device(), 'warp_current_device': str(wp.get_device())}
