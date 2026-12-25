"""Resolve the official Kit/CUDA device pairing once per host boot."""
import json
import os
from pathlib import Path
import subprocess
import time

from shared_runtime.gpu_identity import resolve_gpu_selection

ROOT = Path(__file__).resolve().parents[2]


def selection_for(gpu):
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    override = os.environ.get("ROBODOJO_GRAPHICS_GPU")
    file = ROOT/"cache"/f"physical_gpu_{gpu}.json"
    if file.is_file():
        try:
            cached = json.loads(file.read_text())
            result = cached["selection"]
            if (cached["boot_id"] == boot_id and cached["override"] == override
                    and result["physical_gpu"] == gpu and result["isolated_cuda"]):
                return result
        except (KeyError, OSError, ValueError):
            pass
    for retry in range(5):
        try:
            result = resolve_gpu_selection(gpu,graphics_order="kit_pci")
            break
        except subprocess.SubprocessError:
            if retry == 4:
                raise
            print(f"GPU {gpu}: identity query interrupted, retrying",flush=True)
            time.sleep(3)
    staged = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(dict(boot_id=boot_id,override=override,selection=result),indent=2)+"\n")
    staged.replace(file)
    return result
