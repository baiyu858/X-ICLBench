from pathlib import Path
import fcntl
import json
import os
import subprocess
from importlib import metadata

ROOT=Path(__file__).resolve().parents[2]
STAGE1=ROOT.parent/'rokae_wuji_stage1'
STAGE2=ROOT.parent/'rokae_wuji_stage2'

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def reserve(gpu,output):
    output=Path(output).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):raise ValueError('Use a NEW stage3/runs output directory')
    lock=(ROOT/'runs/stage3.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    processes=subprocess.check_output(['ps','-eo','pid,comm,args'],text=True)
    for line in processes.splitlines():
        fields=line.strip().split(None,2)
        if len(fields)==3 and fields[1].startswith('python') and any(x in fields[2] for x in ('run_stage1.py','run_stage2.py')):
            raise RuntimeError('Prior-stage simulator active: '+line)
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    selected=next([v.strip() for v in row.split(',')] for row in inventory.splitlines() if int(row.split(',')[0])==gpu)
    if int(selected[2])<24000 or int(selected[3])>30:raise RuntimeError('Resource guard refused GPU: '+str(selected))
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    if available<32*1024*1024:raise RuntimeError('Resource guard: <32GiB host memory available')
    output.mkdir(parents=True);(output/'gpu_before.csv').write_text(inventory)
    (output/'gpu_processes_before.csv').write_text(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv'],text=True))
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=selected[1]
    os.environ['SETUPTOOLS_SCM_PRETEND_VERSION']=metadata.version('nvidia-curobo')
    os.environ['HANDSON_ISAACLAB_CACHE']=str(ROOT/'cache/handson')
    return lock,output,{'selected_gpu':selected,'available_host_kib':available}

def curobo_runtime():
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.35,0)
    import warp as wp
    wp.config.kernel_cache_dir=str(ROOT/'cache/warp')
    from .pair_acceleration import enable
    if not getattr(curobo_runtime,'pair_enabled',False):
        enable();curobo_runtime.pair_enabled=True
    import curobo._src.runtime as runtime
    runtime.cache_dir=str(ROOT/'cache/curobo');runtime.cuda_graph_reset=True

def selection_from_inventory(gpu,inventory):
    """Same explicit Kit PCI ordering, from ONE fresh all-device query.

    Avoid this host's blocking indexed nvidia-smi -i queries. No shared helper
    is patched; failed/timed-out fresh inventory must refuse launch.
    Columns: index,uuid,memory.free,utilization.gpu,pci.bus_id.
    """
    import uuid
    rows=[[x.strip() for x in line.split(',')] for line in inventory.splitlines() if line.strip()]
    selected=next(r for r in rows if int(r[0])==gpu)
    uuid.UUID(selected[1].removeprefix('GPU-'))
    def pci(row):
        domain,bus,device=row[4].split(':');slot,fn=device.split('.')
        return tuple(int(x,16) for x in (domain,bus,slot,fn))
    ordered=[r[1] for r in sorted(rows,key=pci)]
    if ordered.count(selected[1])!=1:raise RuntimeError('GPU UUID missing or duplicated in preflight inventory')
    graphics=ordered.index(selected[1]);override=os.environ.get('ROBODOJO_GRAPHICS_GPU')
    if override is not None:
        if not override.isdecimal():raise ValueError('Invalid explicit graphics GPU override')
        graphics=int(override)
    return {'physical_gpu':gpu,'cuda_gpu':0,'graphics_gpu':graphics,'isolated_cuda':True,
            'cuda_visible_devices':selected[1],'gpu_uuid':selected[1],'pci_bus_id':selected[4],
            'graphics_index_source':'explicit_override' if override else 'kit_pci_from_fresh_all_device_resource_inventory',
            'indexed_nvidia_smi_used':False}
