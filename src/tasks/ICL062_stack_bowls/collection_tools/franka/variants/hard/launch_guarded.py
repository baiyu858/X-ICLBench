"""Choose one GPU, admit via the shared guard, and propagate measured acceptance."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from franka_config import load_task_bundle
from icl062_gpu import select_gpu


def main():
    parser=argparse.ArgumentParser(__doc__,add_help=False)
    parser.add_argument('--gpu',default=os.environ.get('GPU','auto'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--preflight',action='store_true')
    args,remaining=parser.parse_known_args()
    if '--help' in remaining or '-h' in remaining:
        return subprocess.call([sys.executable,str(HERE/'run_icl062.py'),'--help'])
    bundle=load_task_bundle()
    environment=bundle['resources']['environment']
    out=args.out or HERE/'outputs'/('demo_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    command=[environment['python'],'-u',str(HERE/'run_icl062.py'),'--out',str(out),*remaining]
    if args.preflight:return subprocess.call([*command,'--preflight'])
    minimum=12288  # estimate: two Frankas, cuRobo, five RGB+depth cameras
    gpu=select_gpu(args.gpu,min_free_mib=minimum)['index']
    result=subprocess.call([environment['resource_launcher'],'--gpu',str(gpu),'--reserve-ram-gib','20',
        '--min-gpu-free-mib',str(minimum),'--',*command,'--gpu',str(gpu)])
    if result:return result
    path=out/'result.json'
    if not path.exists():return 2
    report=json.loads(path.read_text())
    print(json.dumps({'output':str(out),'accepted':bool(report.get('accepted')),'status':report.get('status')},ensure_ascii=False),flush=True)
    return 0 if report.get('accepted') and report.get('output_complete') else 2

if __name__=='__main__':raise SystemExit(main())
