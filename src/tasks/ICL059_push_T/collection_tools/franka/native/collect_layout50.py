"""Run frozen ICL059 cases, preserving failed attempts and resuming accepted cases."""
import argparse,datetime,hashlib,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from franka_config import load_config,save_snapshot

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--plan',type=Path,default=HERE/'collection_plan_v15_75_balanced/plan.json')
    parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--out',type=Path,default=HERE/'outputs/layout150_v15_75_balanced')
    parser.add_argument('--max-user-rss-gib',type=int,default=85);parser.add_argument('--stop-after',type=int,help='Pause for user review after this total accepted count')
    group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--all',action='store_true');group.add_argument('--pilot-only',action='store_true');group.add_argument('--case',help='clean:000 or hard:000')
    args=parser.parse_args();common=load_config();plan=json.loads(args.plan.read_text())
    if common['_sha256']!=plan['franka_config_sha256']:raise ValueError('Shared config differs from plan; regenerate it before collecting')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'franka_config_input.yml').exists():
        if load_config(out/'franka_config_input.yml')['_sha256']!=common['_sha256']:
            raise ValueError('Existing collection directory has a different Franka configuration')
    save_snapshot(out,common)
    checkpoint=out/'review_checkpoint.json'
    if args.stop_after:
        checkpoint.write_text(json.dumps({'stop_after':args.stop_after,'reviewed':False},indent=2)+'\n')
    elif checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if not saved.get('reviewed'):args.stop_after=int(saved['stop_after'])
    rows=plan['entries']
    white=next(row['episode_id'] for row in rows if row['split']=='hard' and row['light_color']=='white')
    pilot_cases={('clean',0),('clean',24),('hard',0),('hard',white)}
    rows=sorted(rows,key=lambda row: (0 if (row['split'],row['episode_id']) in pilot_cases else 1,row['split'],row['episode_id']))
    if args.pilot_only:rows=[r for r in rows if (r['split'],r['episode_id']) in pilot_cases]
    if args.case:
        split,index=args.case.split(':');rows=[r for r in rows if r['split']==split and r['episode_id']==int(index)]
        if not rows:raise ValueError('Unknown case')
    status={'task':plan['task'],'plan':str(args.plan.resolve()),'plan_sha256':hashlib.sha256(args.plan.read_bytes()).hexdigest(),'requested_count':len(rows),'episodes':[]}
    def save_status():
        counts={'clean':0,'hard':0}
        for item in plan['entries']:
            result_path=out/item['split']/f"episode_{item['episode_id']:03d}"/'result.json'
            if result_path.exists():
                record=json.loads(result_path.read_text())
                if record.get('accepted') and record.get('output_complete') and record.get('layout_sha256')==item['layout_sha256']:
                    counts[item['split']]+=1
        status['counts']=counts;status['passed']=sum(counts.values())
        (out/'collection_status.json').write_text(json.dumps(status,indent=2)+'\n')
    save_status()
    for row in rows:
        if args.stop_after and status['passed']>=args.stop_after:
            status.update(status='paused_for_review',review_target=args.stop_after,current_case=None)
            save_status()
            (out/'review_ready.json').write_text(json.dumps(status,indent=2)+'\n')
            print('[REVIEW READY] '+str(status['passed'])+' accepted; stopped before next launch',flush=True)
            return 0
        case=f"{row['split']}:{row['episode_id']:03d}";folder=out/row['split']/f"episode_{row['episode_id']:03d}"
        folder.parent.mkdir(exist_ok=True)
        existing=folder/'result.json'
        if existing.exists():
            result=json.loads(existing.read_text())
            if result.get('accepted') and result.get('output_complete') and result.get('layout_sha256')==row['layout_sha256']:
                status['episodes'].append({'case':case,'path':str(folder),'accepted':True,'resumed':True});continue
            stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            folder.rename(folder.with_name(folder.name+'_failed_'+stamp))
        command=[sys.executable,'-u',str(HERE/'run_icl059.py'),'--plan',str(args.plan.resolve()),'--case',case,'--gpu',str(args.gpu),'--out',str(folder)]
        command=['/home/kangning/.local/bin/robodojo-resource-run','--gpu',str(args.gpu),'--reserve-ram-gib','20','--max-user-rss-gib',str(args.max_user_rss_gib),'--min-gpu-free-mib','16384','--']+command
        status.update(status='running',current_case=case)
        save_status()
        print('[COLLECT] '+case,flush=True)
        previous_log=folder.with_suffix('.log')
        if previous_log.exists():
            stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            previous_log.rename(previous_log.with_name(previous_log.stem+'_previous_'+stamp+'.log'))
        with folder.with_suffix('.log').open('w') as stream:run=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        result=json.loads(existing.read_text()) if existing.exists() else {}
        if run.returncode==0 and result.get('robot_task_success'):
            from finalize_episode import complete_episode
            result=complete_episode(folder)
        accepted=bool(run.returncode==0 and result.get('accepted') and result.get('output_complete'))
        status['episodes'].append({'case':case,'path':str(folder),'exit_code':run.returncode,'accepted':accepted})
        save_status()
        if run.returncode==75 or not accepted:
            status['status']='paused_resource_limit' if run.returncode==75 else 'stopped_failed_episode'
            (out/'collection_status.json').write_text(json.dumps(status,indent=2)+'\n')
            return 75 if run.returncode==75 else 2
    status['complete']=len(status['episodes'])==len(rows) and all(e['accepted'] for e in status['episodes'])
    status.update(status='selected_cases_complete',current_case=None)
    save_status()
    if args.stop_after and status['passed']>=args.stop_after:
        status.update(status='paused_for_review',review_target=args.stop_after)
        (out/'review_ready.json').write_text(json.dumps(status,indent=2)+'\n')
    (out/'collection_status.json').write_text(json.dumps(status,indent=2)+'\n')
    return 0 if status['complete'] else 2
if __name__=='__main__':raise SystemExit(main())
