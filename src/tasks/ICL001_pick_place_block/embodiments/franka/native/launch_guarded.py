"""Resource-admitted demo launch; all authoritative robot defaults remain shared."""
import argparse,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from franka_config import load_config
from icl001_gpu import select_gpu

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--gpu',default='auto');args,remaining=p.parse_known_args()
    load_config()
    if '--preflight' in remaining:
        return subprocess.call([sys.executable,str(HERE/'run_icl001.py'),*remaining])
    gpu=select_gpu(args.gpu,min_free_mib=16384)['index']
    return subprocess.call(['/autodl-fs/data/kangning/icl001/hosts/44397/project/bin/robodojo-resource-run','--gpu',str(gpu),'--reserve-ram-gib','20','--max-user-rss-gib','85','--min-gpu-free-mib','16384','--',sys.executable,'-u',str(HERE/'run_icl001.py'),'--gpu',str(gpu),*remaining])
if __name__=='__main__':raise SystemExit(main())
