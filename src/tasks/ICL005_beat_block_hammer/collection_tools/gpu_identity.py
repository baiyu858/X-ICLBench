"""T05 CUDA identity and Kit adapter selection on this PCI-ordered host."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import subprocess
import uuid

def resolve_t05_gpu(physical_gpu):
    if not isinstance(physical_gpu, int) or physical_gpu < 0:
        raise ValueError('Expected a nonnegative physical GPU index')
    result = subprocess.run(['nvidia-smi', '-i', str(physical_gpu), '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=30)
    (index, device_uuid, bus) = [x.strip() for x in result.stdout.strip().split(',')]
    if int(index) != physical_gpu:
        raise RuntimeError('GPU index changed during identity query')
    uuid.UUID(device_uuid.removeprefix('GPU-'))
    return dict(physical_gpu=physical_gpu, cuda_gpu=0, graphics_gpu=physical_gpu, isolated_cuda=True, cuda_visible_devices=device_uuid, gpu_uuid=device_uuid, pci_bus_id=bus)
