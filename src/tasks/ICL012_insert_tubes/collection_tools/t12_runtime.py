"""T12 launch identities and runtime GPU checks, independent of Vulkan ordinals."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import subprocess
from pathlib import Path
import uuid

def resolve_t12_gpu(physical_gpu):
    if not isinstance(physical_gpu, int) or physical_gpu < 0:
        raise ValueError('Expected a nonnegative physical GPU index')
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=30)
    devices = []
    for line in result.stdout.splitlines():
        (index, device, bus) = [value.strip() for value in line.split(',')]
        uuid.UUID(device.removeprefix('GPU-'))
        devices.append((int(index), device, bus))
    selected = next((row for row in devices if row[0] == physical_gpu), None)
    if selected is None:
        raise ValueError(f'Physical GPU {physical_gpu} is unavailable')
    ordered = sorted(devices, key=lambda row: tuple((int(x, 16) for x in row[2].replace('.', ':').split(':'))))
    graphics = next((i for (i, row) in enumerate(ordered) if row[0] == physical_gpu))
    return {'physical_gpu': physical_gpu, 'cuda_gpu': 0, 'graphics_gpu': graphics, 'gpu_uuid': selected[1], 'cuda_visible_devices': selected[1], 'pci_bus_id': selected[2], 'isolated_cuda': True, 'graphics_index_source': 'full PCI-ordered Kit adapter table; not standalone Vulkan ordinal'}

def resolve_t12_sdk(explicit=None):
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if not (candidate / 'apps/isaaclab.python.headless.rendering.kit').is_file():
            raise ValueError(f'Invalid IsaacLab root: {candidate}')
        return candidate
    local = Path(__file__).resolve().parents[5] / 'RoboDojo/third_party/IsaacLab'
    if not (local / 'apps/isaaclab.python.headless.rendering.kit').is_file():
        raise FileNotFoundError('Pass --isaaclab-root pointing to the installed IsaacLab SDK')
    return local

def verify_t12_runtime(episode):
    import carb
    import torch
    selection = episode.args.gpu_selection
    active = carb.settings.get_settings().get('/renderer/activeGpu')
    if active != selection['graphics_gpu']:
        raise RuntimeError(f"Kit renderer GPU {active} differs from requested adapter {selection['graphics_gpu']}")
    value = float((torch.arange(16, device='cuda:0', dtype=torch.float32) ** 2).sum().cpu())
    torch.cuda.synchronize()
    if value != 1240.0:
        raise RuntimeError('CUDA kernel verification failed after Kit startup')
    capture = episode.native_env.capture_manager
    names = list(episode.native_env.camera_manager.camera_names[0])
    buffers = {f'{names[index]}/{name}': str(buffer.device) for (index, streams) in capture._output_buffers.items() for (name, buffer) in streams.items()}
    required = {f'{camera}/{channel}' for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist') for channel in ('rgb', 'distance_to_image_plane')}
    if not required.issubset(buffers) or any((buffers[key] != 'cuda:0' for key in required)):
        raise RuntimeError(f'Missing/wrong-device RGB-D camera buffers: {buffers}')
    report = {'passed': True, **selection, 'kit_active_gpu': active, 'cuda_kernel_value': value, 'camera_buffers': buffers, 'isaaclab_root': str(episode.args.isaaclab_root)}
    episode.result['runtime_gpu_verification'] = report
    (episode.args.output_dir / 'runtime_gpu_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print('[T12 RUNTIME GPU] ' + json.dumps(report), flush=True)
    return report
