"""Sequential guarded ICL002 collection. Resume skips independently validated episodes."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
PLAN=Path(os.environ.get('ICL002_PLAN_DIR',HERE/'collection_plan_v5_shared_profile'))
OUT=Path(os.environ.get('ICL002_OUT_DIR',HERE/'outputs/layout50_v5_shared_profile'))
delivery=os.environ.get('ICL002_DELIVERY_ROOT','/nas/ouziyi/datasets/sim/ICL002_hanging_mug')
NAS=Path(delivery) if delivery else None
PY=Path(os.environ.get('ICL002_PYTHON','/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python'))
GUARD=Path(os.environ.get('ICL002_GUARD','/home/kangning/.local/bin/robodojo-resource-run'))
sys.path.insert(0,str(HERE))
from validate_episode import validate


def memory():
    rss_kib=0
    for line in subprocess.check_output(['ps','-eo','uid,rss='],text=True).splitlines()[1:]:
        parts=line.split()
        if len(parts)==2 and int(parts[0])==os.getuid():rss_kib+=int(parts[1])
    with open('/proc/meminfo') as f:
        available_kib=next(int(line.split()[1]) for line in f if line.startswith('MemAvailable:'))
    return rss_kib/1048576,available_kib/1048576


def status(out,state,detail=None):
    out.mkdir(parents=True,exist_ok=True)
    (out/'collection_status.json').write_text(json.dumps({'state':state,'detail':detail,'updated_unix_s':time.time()},indent=2)+'\n')


def run_case(row,gpu):
    split=row['split'];idx=int(row['episode_id']);episode=OUT/split/f'episode_{idx:03d}'
    scene=PLAN/split/f'episode_{idx:03d}'/'scene_icl002.yml'
    if hashlib.sha256(scene.read_bytes()).hexdigest()!=row['scene_sha256']:
        raise RuntimeError(f'Frozen scene hash mismatch: {scene}')
    if (episode/'storage_validation.json').is_file():
        try:
            validate(episode)
            return 'accepted'
        except Exception:pass
    if episode.exists():
        status(OUT,'paused',f'Existing incomplete output requires inspection: {episode}')
        return 'paused'
    rss,avail=memory()
    free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if rss+20>85 or avail<48 or free<16384:
        status(OUT,'paused',{'reason':'entry_resource_check','rss_gib':rss,'mem_available_gib':avail,'gpu_free_mib':free,'case':f'{split}:{idx:03d}'})
        return 'paused'
    runner=HERE.parent/f'icl002_hanging_mug_franka_{row["side"]}_fast30_close_smooth/run_icl002.py'
    command=[str(GUARD),'--gpu',str(gpu),'--reserve-ram-gib','20','--max-user-rss-gib','85',
             '--min-gpu-free-mib','16384','--',str(PY),str(runner),'--gpu',str(gpu),'--side',row['side'],
             '--table-style',row['table_style'],'--config',str(scene),'--episode-id',str(idx),
             '--seed',row['seed'],'--franka-config',str(HERE.parents[1]/'franka_config/franka.yml'),
             '--out',str(episode)]
    episode.parent.mkdir(parents=True,exist_ok=True)
    log=OUT/'collection.log'
    with log.open('a') as stream:
        stream.write(f'\nSTART {split}:{idx:03d} rss={rss:.2f}GiB avail={avail:.2f}GiB gpu_free={free}MiB\n');stream.flush()
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        start=time.monotonic();ready_seen=None;interrupted=False
        while process.poll() is None:
            time.sleep(5)
            rss,avail=memory()
            if rss>=85 or avail<32:
                os.killpg(process.pid,signal.SIGINT)
                status(OUT,'paused',{'reason':'runtime_resource_stop','rss_gib':rss,'mem_available_gib':avail,'case':f'{split}:{idx:03d}'})
                return 'paused'
            if (episode/'shutdown_ready.json').is_file():
                ready_seen=ready_seen or time.monotonic()
                if not interrupted and time.monotonic()-ready_seen>15:
                    os.killpg(process.pid,signal.SIGINT);interrupted=True
            if time.monotonic()-start>1200:
                os.killpg(process.pid,signal.SIGINT)
                status(OUT,'paused',{'reason':'episode_timeout','case':f'{split}:{idx:03d}'})
                return 'paused'
        stream.write(f'EXIT {split}:{idx:03d} code={process.returncode}\n');stream.flush()
    if not (episode/'result.json').is_file():
        reason='guarded_launch_refused' if process.returncode==75 else 'no_result'
        status(OUT,'paused',{'reason':reason,'case':f'{split}:{idx:03d}','exit_code':process.returncode,
                             'entry_rss_gib':rss,'entry_mem_available_gib':avail,'entry_gpu_free_mib':free})
        return 'paused'
    try:
        report=validate(episode)
    except Exception as error:
        status(OUT,'paused',{'reason':'episode_failed_validation','case':f'{split}:{idx:03d}','error':str(error),
                             'exit_code':process.returncode})
        return 'paused'
    # The NAS copy is the final delivery. Preserve local evidence for retry and audit.
    if NAS is not None:
        target=NAS/split/f'episode_{idx:03d}'
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(episode,target,ignore=shutil.ignore_patterns('tmp','kit_runtime','__pycache__'))
    status(OUT,'running',{'last_accepted':f'{split}:{idx:03d}','frames':report['frames']})
    return 'accepted'


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--gpu',type=int,default=2)
    parser.add_argument('--split',choices=['all','clean','hard'],default='all')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    rows=list(csv.DictReader((PLAN/'layout50.csv').open()))
    assert len(rows)==50 and sum(r['split']=='clean' for r in rows)==25 and sum(r['split']=='hard' for r in rows)==25
    pilot_file=PLAN/'pilot_validation.json'
    pilot=json.loads(pilot_file.read_text()) if pilot_file.is_file() else {}
    if not pilot.get('physics_gate_passed') or set(pilot.get('accepted_sides',[]))!={'left','right'}:
        status(OUT,'paused',{'reason':'250hz_physics_pilots_not_accepted','pilot_validation':str(pilot_file)})
        return 2
    selected=[row for row in rows if args.split=='all' or row['split']==args.split]
    if args.limit is not None:selected=selected[:args.limit]
    status(OUT,'running',{'selected':len(selected),'split':args.split})
    for row in selected:
        if run_case(row,args.gpu)!='accepted':return 2
    status(OUT,'complete',{'accepted':len(selected),'split':args.split,'delivery':str(NAS) if NAS else None})
    return 0


if __name__=='__main__':raise SystemExit(main())
