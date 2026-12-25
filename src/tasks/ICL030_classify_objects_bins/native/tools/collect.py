"""Resumable multi-GPU collection. Acceptance always requires real task success."""
from pathlib import Path
import argparse,concurrent.futures,datetime,json,os,subprocess,sys,time,hashlib,shutil,fcntl
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'runtime'))

def dump(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)

def acceptance(returncode,result,exit_info):
    return bool(returncode==0 and exit_info.get('process_exit_code')==0 and
        result.get('complete_task') and result.get('success') and result.get('official_reward_passed') and
        result.get('strict_success',{}).get('success') and result.get('modalities',{}).get('passed'))

def source_hashes():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('src','tools','configs','assets','runtime/shared_runtime','runtime/RoboDojo')
        for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.usd','.yml','.yaml')}

def gpu_ready(gpu,free_mib):
    if free_mib.get(gpu,0)<12288:return False
    with (ROOT/'cache'/f'gpu{gpu}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpus',type=int,nargs='+',required=True);p.add_argument('--target',type=int,default=75)
    p.add_argument('--profiles',nargs='+',choices=['clean','hard'],default=['clean','hard']);p.add_argument('--max-attempts',type=int,default=450)
    p.add_argument('--adopt-validated-pilots',action='store_true')
    p.add_argument('--timeout',type=int,default=1800);a=p.parse_args()
    if len(set(a.gpus))!=len(a.gpus):raise ValueError('Repeated GPU')
    summary_path=ROOT/'reports/collection_summary.json'
    summary=json.loads(summary_path.read_text()) if summary_path.exists() else {'attempts':[],'accepted':{'clean':[],'hard':[]}}
    accepted=summary['accepted'];running={};attempted=len(summary['attempts'])
    policy=json.loads((ROOT/'configs/collection_policy.json').read_text()) if (ROOT/'configs/collection_policy.json').exists() else {}
    expected_layout=policy.get('layout_version')
    if not set(a.profiles)<=set(policy.get('profiles',a.profiles)):raise ValueError('Profile disabled by collection policy')
    if not set(a.gpus)<=set(policy.get('gpus',a.gpus)):raise ValueError('GPU outside current four-card policy')
    for folder in (ROOT/'reports/attempts').glob('*_seed*'):
        try:
            profile=folder.name.split('_seed')[0];seed=int(folder.name.split('_seed')[1].split('_')[0])
            attempted=max(attempted,seed-(10000 if profile=='clean' else 303000)+1)
        except ValueError:continue
    frozen=source_hashes();freeze_file=ROOT/'reports'/('collection_freeze_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
    dump(freeze_file,{'hashes':frozen,'physics_profile':json.loads((ROOT/'configs/asset_physics.json').read_text()),
        'gpus':a.gpus,'target_per_profile':a.target})
    summary['source_freeze']=str(freeze_file)
    physics_hash=hashlib.sha256((ROOT/'configs/asset_physics.json').read_bytes()).hexdigest()
    def adopt_pilots():
        seen={row['output'] for row in summary['attempts']}|{row['output'] for row in running.values()}
        candidates=list((ROOT/'reports').glob('expert_*/result.json'))+list((ROOT/'reports/attempts').glob('*/result.json'))
        for result_file in sorted(candidates):
            out=result_file.parent
            if str(out) in seen:continue
            try:
                result=json.loads(result_file.read_text());exit_info=json.loads((out/'exit_code.json').read_text())
                manifest=json.loads((out/'layout_manifest.json').read_text())
                hashes=json.loads((out/'executed_source_sha256.json').read_text())
            except (FileNotFoundError,json.JSONDecodeError):continue
            profile=manifest['profile']
            if profile not in a.profiles or len(accepted[profile])>=a.target:continue
            if expected_layout and manifest.get('layout_version')!=expected_layout:continue
            if hashes.get('configs/asset_physics.json')!=physics_hash or not acceptance(exit_info.get('exit_code'),result,exit_info):continue
            if profile=='hard' and not manifest['environment'].get('background_appearance'):continue
            if any(row['seed']==manifest['seed'] for row in accepted[profile]):continue
            dest=ROOT/'datasets'/profile/f'episode_{len(accepted[profile]):03d}_seed{manifest["seed"]}'
            dest.symlink_to(out,target_is_directory=True)
            item={'profile':profile,'seed':manifest['seed'],'output':str(out),'accepted':True,
                  'dataset_path':str(dest),'origin':'validated_pilot','returncode':0}
            accepted[profile].append(item.copy());summary['attempts'].append(item)
            print('ADOPT',json.dumps(item),flush=True)
        dump(summary_path,summary)
    stop=False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        while not stop:
            if source_hashes()!=frozen:raise RuntimeError('Collection source changed after freeze; no new attempts allowed')
            if a.adopt_validated_pilots:adopt_pilots()
            available_kib=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
            if shutil.disk_usage(ROOT).free<30*1024**3:raise RuntimeError('Collection stopped by low disk capacity (<30 GiB free)')
            query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            free_mib={int(row.split(',')[0]):int(row.split(',')[1]) for row in query.splitlines()}
            for gpu in a.gpus:
                if any(v['gpu']==gpu for v in running.values()):continue
                if available_kib<32*1024**2 or not gpu_ready(gpu,free_mib):continue
                pending=[profile for profile in a.profiles if len(accepted[profile])+sum(v['profile']==profile for v in running.values())<a.target]
                if not pending or attempted>=a.max_attempts:continue
                profile=min(pending,key=lambda v:len(accepted[v])+sum(job['profile']==v for job in running.values()));seed=(10000 if profile=='clean' else 303000)+attempted
                out=ROOT/'reports/attempts'/f'{profile}_seed{seed}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
                out.parent.mkdir(exist_ok=True)
                cmd=[sys.executable,str(ROOT/'tools/launch.py'),'--gpu',str(gpu),'--mode','expert','--profile',profile,'--seed',str(seed),'--timeout',str(a.timeout),'--output',str(out)]
                def execute(command):return subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).returncode
                future=pool.submit(execute,cmd);running[future]={'gpu':gpu,'profile':profile,'seed':seed,'output':str(out),'attempt_index':attempted};attempted+=1
                available_kib-=8*1024**2
                print('LAUNCH',json.dumps(running[future]),flush=True)
            if not running:
                if attempted<a.max_attempts and any(len(accepted[x])<a.target for x in a.profiles):
                    print('WAIT GPU slots/VRAM/host memory',flush=True);time.sleep(10);continue
                break
            done,_=concurrent.futures.wait(running,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                item=running.pop(future);item['returncode']=future.result();out=Path(item['output']);item['accepted']=False
                result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
                exit_info=json.loads((out/'exit_code.json').read_text()) if (out/'exit_code.json').exists() else {}
                valid=acceptance(item['returncode'],result,exit_info)
                if expected_layout:
                    manifest=json.loads((out/'layout_manifest.json').read_text()) if (out/'layout_manifest.json').exists() else {}
                    valid=valid and manifest.get('layout_version')==expected_layout
                if valid and len(accepted[item['profile']])<a.target:
                    # Successful attempts are immutable; accepted datasets index them without
                    # duplicating large five-camera depth/video files or deleting evidence.
                    dest=ROOT/'datasets'/item['profile']/f'episode_{len(accepted[item["profile"]]):03d}_seed{item["seed"]}'
                    dest.symlink_to(out,target_is_directory=True);item.update(accepted=True,dataset_path=str(dest));accepted[item['profile']].append(item.copy())
                else:item['reason']='valid_surplus_after_quota' if valid else result.get('error',result.get('strict_success',{}).get('failure_reasons',exit_info.get('termination_reason','launch_or_capture_failure')))
                summary['attempts'].append(item);dump(summary_path,summary)
                print('RESULT',json.dumps(item,ensure_ascii=False),flush=True)
            summary['running']=list(running.values());summary['counts']={k:len(v) for k,v in accepted.items()};dump(summary_path,summary)
            if all(len(accepted[x])>=a.target for x in a.profiles) and not running:break
    complete=all(len(accepted[x])>=a.target for x in a.profiles)
    summary.update(complete=complete,running=[],counts={k:len(v) for k,v in accepted.items()});dump(summary_path,summary)
    return 0 if complete else 1

if __name__=='__main__':raise SystemExit(main())
