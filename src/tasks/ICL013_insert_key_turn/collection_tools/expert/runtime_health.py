"""Probe CUDA in a disposable process before consuming a human layout."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import os
import subprocess
import sys
from datetime import datetime
import uuid
from pathlib import Path
import signal
import time
import tempfile

def atomic_json(path, value):

    def encode(item):
        import numpy as np
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f'Object of type {type(item).__name__} is not JSON serializable')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    (fd, temporary) = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, default=encode)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

def process_tree(root, known=None):
    """Track descendants by PID and Linux start time, including new sessions."""
    known = dict(known or {})
    table = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            value = path.read_text()
            fields = value[value.rfind(')') + 2:].split()
            table[int(path.parent.name)] = (int(fields[1]), fields[19])
        except (OSError, ValueError, IndexError):
            continue
    if root in table and (root not in known or known[root] == table[root][1]):
        known[root] = table[root][1]
    changed = True
    while changed:
        changed = False
        for (pid, (parent, start)) in table.items():
            if parent in known and parent in table and (known[parent] == table[parent][1]) and (pid not in known):
                known[pid] = start
                changed = True
    return known

def terminate_tree(root, known=None, grace=5.0):
    known = process_tree(root, known)
    sent = []

    def alive(pid, start):
        try:
            stat = (Path('/proc') / str(pid) / 'stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            return fields[19] == start and fields[0] != 'Z'
        except (OSError, IndexError):
            return False
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for (pid, start) in known.items():
            if pid == os.getpid() or not alive(pid, start):
                continue
            try:
                os.kill(pid, sig)
                sent.append(dict(pid=pid, signal=sig.name))
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            end = time.monotonic() + grace
            while time.monotonic() < end and any((alive(p, s) for (p, s) in known.items())):
                time.sleep(0.05)
    return sent

def resolve_task_gpu(index):
    """Resolve CUDA UUID without the standalone Vulkan loader's unstable order.

    Kit's PCI adapter index has been verified against this host's GPU table.
    """
    if not isinstance(index, int) or index < 0:
        raise ValueError('Invalid physical GPU index')
    query = subprocess.run(['nvidia-smi', '-i', str(index), '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=30)
    (physical, device, bus) = [x.strip() for x in query.stdout.strip().split(',')]
    if int(physical) != index:
        raise RuntimeError('GPU identity changed')
    uuid.UUID(device.removeprefix('GPU-'))
    return dict(physical_gpu=index, cuda_gpu=0, graphics_gpu=index, isolated_cuda=True, cuda_visible_devices=device, gpu_uuid=device, pci_bus_id=bus)
CUDA_PROBE = "\nimport json, torch\ntorch.cuda.init()\nx = torch.arange(16, dtype=torch.float32, device='cuda:0')\nvalue = float((x * x).sum().cpu())\ntorch.cuda.synchronize()\nassert value == 1240.0, value\nprint(json.dumps({'device': torch.cuda.get_device_name(0), 'value': value}))\n"

def probe_cuda(selection, timeout=120):
    """Require actual allocation, kernel execution and synchronization, not NVML."""
    environment = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=selection['cuda_visible_devices'])
    report = dict(checked_at=datetime.now().astimezone().isoformat(), physical_gpu=selection['physical_gpu'], gpu_uuid=selection.get('gpu_uuid'), healthy=False)
    try:
        result = subprocess.run([sys.executable, '-c', CUDA_PROBE], env=environment, capture_output=True, text=True, timeout=timeout)
        report.update(returncode=result.returncode, stdout=result.stdout[-4000:], stderr=result.stderr[-4000:])
        if result.returncode == 0:
            data = _public_loads(result.stdout.splitlines()[-1])
            report.update(healthy=data['value'] == 1240.0, device=data['device'])
    except (subprocess.TimeoutExpired, OSError, ValueError, KeyError) as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    return report

def infrastructure_failure(entry, log_text=''):
    """Keep driver/runtime failures separate from an attempted task failure."""
    if entry.get('accepted'):
        return False
    if entry.get('runtime_incomplete') or entry.get('status') == 'timed_out':
        return True
    text = '\n'.join(entry.get('failure_reasons', [])) + '\n' + log_text
    markers = ('requires CUDA', 'CUDA unknown error', 'CUDA error 999', 'CUDA error: unknown error', 'Failed to create primary CUDA context', 'cudaErrorUnknown', 'CUDA out of memory', 'cudaErrorMemoryAllocation')
    markers += ('no suitable CUDA GPU', 'no GPU foundation')
    return entry.get('failure_stage') == 'infrastructure' or any((m in text for m in markers))
