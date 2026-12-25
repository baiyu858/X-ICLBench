from pathlib import Path
import sys

from shared_runtime.gpu_identity import resolve_gpu_selection
from shared_runtime.official_launch import launch_official_app

root = Path(__file__).resolve().parents[2]
repo = root / "runtime/RoboDojo"
gpu = int(sys.argv[1])
selection = resolve_gpu_selection(gpu)
print("GPU selection", selection, flush=True)
app = launch_official_app(
    repo, gpu, isolate_cuda=True, gpu_selection=selection,
    extra_kit_args=f"--/log/file={root / 'reports/app_probe_kit.log'} --/app/settings/persistent=false --/app/extensions/registryEnabled=false",
)
try:
    import torch
    print("CUDA arithmetic", torch.arange(8, device="cuda").sum().item(), flush=True)
    print("[APP SMOKE PASS]", flush=True)
finally:
    app.close(wait_for_replicator=False)
