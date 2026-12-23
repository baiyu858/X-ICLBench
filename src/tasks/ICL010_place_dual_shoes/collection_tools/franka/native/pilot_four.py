"""Collect four review pilots under the shared resource launcher, stopping on the first failure."""
import argparse
import json
import signal
import sys
from pathlib import Path

from collect_shoebox50 import accepted,resource_state,run_child,stop_with_child,write_json

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'out'
PLAN=OUT/'icl010_collection_plan_v8/plan.json'
PYTHON=Path('/root/autodl-fs/ouziyi/isaac51/bin/python')
LAUNCHER=Path('/autodl-fs/data/kangning/icl010_place_dual_shoes_25504/project/bin/robodojo-resource-run')
SLOTS=(('clean',0),('hard',0),('clean',1),('hard',1))

def main():
    signal.signal(signal.SIGTERM,stop_with_child)
    signal.signal(signal.SIGINT,stop_with_child)
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--gpu',type=int,default=2)
    parser.add_argument('--plan',type=Path,default=PLAN)
    parser.add_argument('--slots',default='clean:0,hard:0,clean:1,hard:1',
                        help='Comma-separated split:index pilots to run')
    args=parser.parse_args()
    slots=[]
    for item in args.slots.split(','):
        split,index=item.split(':',1)
        if split not in ('clean','hard') or not 0<=int(index)<25:
            parser.error('Invalid --slots item: '+item)
        slots.append((split,int(index)))
    plan=json.loads(args.plan.read_text())
    version=args.plan.parent.name.rsplit('_',1)[-1]
    rows={(e['split'],e['episode_id']):e for e in plan['entries']}
    status_path=args.plan.parent/'pilot_four_status.json'
    status={'plan':str(args.plan),'gpu':args.gpu,'slots':{}}
    for split,index in slots:
        key=f'{split}_{index:03d}';entry=rows[(split,index)]
        if key in status['slots']:continue
        destination=OUT/f'ICL010_{version}_pilot_{key}'
        if destination.exists():
            okay,reason=accepted(destination,entry,plan)
            if not okay:raise RuntimeError(f'Existing pilot {destination} failed validation: {reason}')
            status['slots'][key]={'passed':True,'output':str(destination),'reused':True}
            write_json(status_path,status)
            continue
        state=resource_state(args.gpu)
        if state['user_rss_gib']+20>100 or state['host_available_gib']<48 or state['gpu_free_mib']<12288:
            status['slots'][key]={'passed':False,'paused':'resource admission','measured':state}
            write_json(status_path,status)
            print('[PAUSED] '+json.dumps(state),flush=True)
            return 75
        command=[str(LAUNCHER),'--gpu',str(args.gpu),'--reserve-ram-gib','20',
                 '--max-user-rss-gib','100','--min-gpu-free-mib','12288','--',
                 str(PYTHON),'-u',str(HERE/'run_icl010.py'),'--config',entry['config'],
                 '--franka-config',plan['franka_config'],'--franka-resources',plan['shared_resources'],
                 '--table-style',entry['table_style'],'--gpu',str(args.gpu),
                 '--graphics-gpu',str(args.gpu),'--episode-id',str(index),
                 '--seed',str(entry['seed']),'--out',str(destination),
                 '--motion-backend','curobo','--speed-profile','fast']
        log=args.plan.parent/f'pilot_{key}.log'
        print(f'[RUN] {key} gpu={args.gpu} {destination}',flush=True)
        rc=run_child(command,destination,log,1800,args.gpu)
        okay,reason=accepted(destination,entry,plan) if destination.is_dir() else (False,'No output directory')
        status['slots'][key]={'passed':bool(rc==0 and okay),'output':str(destination),'log':str(log),
                              'returncode':rc,'reason':reason,'measured_at_start':state}
        write_json(status_path,status)
        print(f'[RESULT] {key} rc={rc} accepted={okay} {reason}',flush=True)
        if rc!=0 or not okay:return 75 if rc==75 else 2
    status['passed']=True
    write_json(status_path,status)
    return 0

if __name__=='__main__':raise SystemExit(main())
