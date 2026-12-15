"""Durable sequential 25+25 collector; resource refusals pause, slots never change."""
from pathlib import Path
import argparse,fcntl,json,os,signal,subprocess,sys,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from franka_config import load_task_bundle
from icl032_collection import sha,write_json,verify_frozen,accept_episode
from icl032_gpu import select_gpu
WRAPPER='/autodl-fs/data/kangning/icl032_sort_blocks_size_20261108/bin/resource-run'

def collect(args):
    plan=json.loads(args.plan.read_text());verify_frozen(plan,load_task_bundle())
    assigned=[r for r in plan['entries'] if r['worker']==args.worker]
    plan['pilots']=[f"{split}:{min(r['episode_id'] for r in assigned if r['split']==split):03d}" for split in ['clean','hard']]
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'collector.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status_path=root/'collection_status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {'plan':str(args.plan),'plan_sha256':sha(args.plan),'episodes':{},'target':{s:sum(r['split']==s for r in assigned) for s in ['clean','hard']},'attempts':{}}
    if status['plan_sha256']!=sha(args.plan):raise ValueError('Output directory belongs to another frozen plan')
    def save(state,**extra):
        status.update(state=state,updated_unix=time.time(),**extra)
        status['passed']={s:sum(v.get('accepted',False) for k,v in status['episodes'].items() if k.startswith(s+':')) for s in ['clean','hard']}
        write_json(status_path,status)
    def review_ok():
        path=root/'pilot_review.json'
        if not path.exists():return False
        review=json.loads(path.read_text())
        return review.get('approved') is True and review.get('plan_sha256')==sha(args.plan) and all(review.get('cases',{}).get(k,{}).get('layout_sha256')==next(r['layout_sha256'] for r in plan['entries'] if k==f"{r['split']}:{r['episode_id']:03d}") for k in plan['pilots'])
    rows=sorted(assigned,key=lambda r:(f"{r['split']}:{r['episode_id']:03d}" not in plan['pilots'],r['episode_id'],r['split']))
    save('starting')
    for row in rows:
        key=f"{row['split']}:{row['episode_id']:03d}"
        out=root/'episodes'/row['split']/f"episode_{row['episode_id']:03d}"
        accepted,why=accept_episode(out,row,plan)
        if accepted:
            status['episodes'][key]={'accepted':True,'directory':str(out)};save('running');continue
        if key not in plan['pilots'] and not review_ok():save('awaiting_pilot_review',current_case=None);return 0
        if args.pilot_only and key not in plan['pilots']:save('awaiting_pilot_review',current_case=None);return 0
        attempts=status['attempts'].get(key,0)
        if out.exists():
            failed=root/'failed'/f"{row['split']}_{row['episode_id']:03d}_attempt_{attempts:02d}"
            failed.parent.mkdir(parents=True,exist_ok=True)
            if failed.exists():save('paused_existing_failed_directory',error=str(failed));return 2
            out.rename(failed)
        success=False
        while attempts<args.max_attempts:
            verify_frozen(plan,load_task_bundle())
            try:gpu=select_gpu(args.gpu,min_free_mib=12288)['index']
            except Exception as exc:save('paused_resources',current_case=key,error=str(exc));return 75
            attempts+=1;status['attempts'][key]=attempts
            log=root/'logs'/f"{row['split']}_{row['episode_id']:03d}_attempt_{attempts:02d}.log";log.parent.mkdir(parents=True,exist_ok=True)
            cmd=[WRAPPER,'--gpu',str(gpu),'--reserve-ram-gib','20','--max-user-rss-gib','85','--min-gpu-free-mib','12288','--',sys.executable,'-u',str(HERE/'run_icl032.py'),'--plan',str(args.plan),'--case',key,'--gpu',str(gpu),'--out',str(out)]
            save('running',current_case=key,current_gpu=gpu,current_log=str(log))
            print(f'[COLLECT] {key} attempt={attempts} GPU={gpu}',flush=True)
            with log.open('w') as stream:
                child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=child.wait(timeout=args.timeout)
                except (subprocess.TimeoutExpired,KeyboardInterrupt):
                    child.send_signal(signal.SIGTERM)
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    save('paused_timeout_or_interrupt',current_case=key);return 2
            log_text=log.read_text(errors='replace')
            if code==75 or 'REFUSED:' in log_text or 'RESOURCE STOP:' in log_text:
                status['attempts'][key]=attempts-1
                save('paused_resources',current_case=key,error='\n'.join(log_text.splitlines()[-8:]));return 75
            success,why=accept_episode(out,row,plan,independent=True)
            status['episodes'][key]={'accepted':success,'directory':str(out),'attempt':attempts,'reason':why,'return_code':code}
            if success:
                for camera,filename in [('head','video.mp4'),('left_front','video_left_front.mp4'),('right_front','video_right_front.mp4')]:
                    subprocess.run(['ffmpeg','-v','error','-i',str(out/filename),'-frames:v','1','-y',str(out/f'initial_{camera}.png')],check=True)
                print(f'[ACCEPTED] {key}',flush=True);save('running');break
            error=''
            if (out/'result.json').exists():error=json.loads((out/'result.json').read_text()).get('error','')
            retryable=any(t in error for t in ['Tracking failed','Target did not lift','Planning failed','No feasible approach','Pregrasp centering failed'])
            if not retryable or attempts>=args.max_attempts:save('paused_episode_failed',current_case=key,error=why+' '+error);return 2
            failed=root/'failed'/f"{row['split']}_{row['episode_id']:03d}_attempt_{attempts:02d}";failed.parent.mkdir(parents=True,exist_ok=True);out.rename(failed)
        if not success:save('paused_attempt_limit',current_case=key);return 2
    save('completed',current_case=None);return 0

if __name__=='__main__':
    a=argparse.ArgumentParser(__doc__);a.add_argument('--plan',type=Path,default=HERE/'collection_plan50_v1/plan.json');a.add_argument('--out',type=Path,default=HERE/'outputs/collection50_v1');a.add_argument('--worker',type=int,required=True);a.add_argument('--gpu',default='auto');a.add_argument('--pilot-only',action='store_true');a.add_argument('--max-attempts',type=int,default=2);a.add_argument('--timeout',type=int,default=1800);args=a.parse_args();args.plan=args.plan.resolve()
    try:raise SystemExit(collect(args))
    except Exception as exc:
        args.out.mkdir(parents=True,exist_ok=True)
        write_json(args.out/'collector_error.json',{'error':repr(exc),'timestamp_unix':time.time()})
        raise
