"""Run at most two task-owned collectors, with checked pilots and bounded retries."""
import argparse,csv,fcntl,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
import yaml
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from franka_config import load_config,save_snapshot
from collect_icl010_layout50 import DEFAULT,RUNTIME,accepted,atomic_json,digest,validate_plan

def verified(path,entry,plan):
    passed,error=accepted(path,entry,plan)
    if not passed:return False,error
    try:
        report=json.loads((path/'result.json').read_text());scene=yaml.safe_load((path/'scene_config_used.yml').read_text())
        assert all(v['xy_error_m']<=.015 for v in report['evaluation']['objects'].values()),'Collection quality gate: shoe XY error exceeds 15mm'
        assert report['table_appearance']['style']==entry['table_style'],'Wrong table appearance'
        assert scene['objects']==entry['objects'],'Configured object layout differs from frozen plan'
        if entry['split']=='hard':
            expected=scene['hard_randomization']['lighting']['color_rgb']
            assert np.allclose(report['light_stage_readback']['color_rgb'],expected,atol=1e-5),'Wrong RGB light'
            assert sorted(report['clutter_settled_positions_m'])==sorted(entry['clutter_names']),'Missing physical clutter'
        return True,''
    except Exception as exc:return False,str(exc)

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--plan',type=Path,default=DEFAULT);ap.add_argument('--gpus',nargs='+',type=int,default=[4,5])
    ap.add_argument('--pilot-root',type=Path,default=HERE.parent/'out/ICL010_layout50_30fps_v3')
    ap.add_argument('--out',type=Path,default=HERE.parent/'out/ICL010_layout50_30fps_final')
    ap.add_argument('--run',action='store_true');a=ap.parse_args()
    if not 1<=len(a.gpus)<=2 or len(set(a.gpus))!=len(a.gpus):ap.error('Use one or two distinct GPUs')
    plan=validate_plan(a.plan);live=load_config();frozen=load_config(plan['franka_config'])
    assert live['_sha256']==frozen['_sha256']==plan['franka_config_sha256'],'Public configuration changed since plan was frozen'
    pilots={}
    for idx in (1,26):
        entry=plan['episodes'][idx-1]
        good=[p for p in sorted(a.pilot_root.glob(f'episode_{idx:03d}_attempt_*')) if p.is_dir() and verified(p,entry,plan)[0]]
        if not good:raise RuntimeError(f'Pilot {idx} has no verified successful recording')
        pilots[idx]=good[-1].resolve()
    print('PASS: current common configuration, all 50 layouts, pilot physics/data/appearance checks',flush=True)
    if not a.run:return 0
    a.out.mkdir(parents=True,exist_ok=True);lock=(a.out/'parallel.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('A parallel collector already owns this output root')
    manifest={'plan_sha256':digest(a.plan),'runtime_sha256':{name:digest(HERE/name) for name in RUNTIME},'orchestrator_sha256':digest(__file__),'gpus':a.gpus,'pilot_sources':{str(k):str(v) for k,v in pilots.items()},'collection_xy_tolerance_m':.015,'policy':'two_or_fewer_workers; balanced_once_then_cautious_twice; unchanged_layout_and_checks'}
    mp=a.out/'parallel_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Code/config changed; use a new output root and preserve this one'
    else:atomic_json(mp,manifest)
    save_snapshot(a.out,frozen);(a.out/'episodes').mkdir(exist_ok=True)
    roots=[]
    for profile in ('balanced','cautious'):
        for gpu in a.gpus:
            root=a.out/f'{profile}_gpu{gpu}';root.mkdir(exist_ok=True);roots.append(root)
            for idx,source in pilots.items():
                link=root/f'episode_{idx:03d}_attempt_000'
                if not link.exists():link.symlink_to(source,target_is_directory=True)
            atomic_json(root/'imports.json',{'verified_pilots':{str(k):str(v) for k,v in pilots.items()},'note':'Imported recordings retain their original runtime provenance in the source collection manifest'})
    def inventory():
        rows=[]
        for e in plan['episodes']:
            idx=e['episode_id'];candidates=([pilots[idx]] if idx in pilots else [])
            for root in roots:candidates.extend(sorted(root.glob(f'episode_{idx:03d}_attempt_*')))
            found=next((p for p in candidates if p.is_dir() and verified(p,e,plan)[0]),None)
            row={'episode_id':idx,'split':e['split'],'table_style':e['table_style'],'light':e['light'],'passed':found is not None,'source':str(found.resolve()) if found else ''}
            if found:
                r=json.loads((found/'result.json').read_text());row.update(speed_profile=r.get('speed_profile'),frames=r['episode_bundle']['observation_frames'],wall_elapsed_s=r.get('wall_elapsed_s'),evaluation=r['evaluation'])
                link=a.out/'episodes'/f'ICL010_episode_{idx:03d}'
                if not link.exists():link.symlink_to((found/f'ICL010_episode_{idx:03d}').resolve(),target_is_directory=True)
            rows.append(row)
        atomic_json(a.out/'collection_status.json',rows)
        with (a.out/'collection_status.csv').open('w') as f:
            keys=['episode_id','split','table_style','light','passed','speed_profile','frames','source']
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        atomic_json(a.out/'progress.json',{'passed':sum(r['passed'] for r in rows),'total':50,'clean_passed':sum(r['passed'] for r in rows if r['split']=='clean'),'hard_passed':sum(r['passed'] for r in rows if r['split']=='hard'),'updated_unix_s':time.time()})
        return rows
    workers=[]
    try:
        for profile in ('balanced','cautious'):
            rows=inventory();pending=[r['episode_id'] for r in rows if not r['passed']]
            if not pending:break
            workers=[]
            for offset,gpu in enumerate(a.gpus):
                ids=pending[offset::len(a.gpus)]
                if not ids:continue
                # Transient utilization spikes must not cancel another already-running worker.
                waiting_since=time.monotonic()
                while True:
                    usage=subprocess.run(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                    if usage.returncode:raise RuntimeError(usage.stderr)
                    free,util=map(int,usage.stdout.strip().split(','))
                    if free>=32768 and util<=20:break
                    print(f'[RESOURCE WAIT] GPU {gpu}: free={free} MiB utilization={util}%; existing tasks remain untouched',flush=True)
                    if time.monotonic()-waiting_since>600:break
                    time.sleep(10)
                if free<32768 or util>20:
                    print(f'[DEFER] GPU {gpu} stayed busy; its slots remain pending for the next round',flush=True);continue
                root=a.out/f'{profile}_gpu{gpu}';cache=root/f'.kit_cache_gpu{gpu}'
                source_cache=a.pilot_root/'.kit_cache_gpu5'
                if not cache.exists() and source_cache.exists():shutil.copytree(source_cache,cache,symlinks=True)
                command=[sys.executable,'-u',str(HERE/'collect_icl010_layout50.py'),'--plan',str(a.plan),'--out',str(root),'--gpu',str(gpu),'--speed-profile',profile,'--attempts','1' if profile=='balanced' else '2','--run','--ids',*map(str,ids)]
                stream=(a.out/f'{profile}_gpu{gpu}.log').open('a');child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                workers.append((child,stream));print(f'[START] GPU {gpu}, {profile}, {len(ids)} slots, log={stream.name}',flush=True)
            next_update=0
            while any(child.poll() is None for child,_ in workers):
                if time.monotonic()>next_update:
                    rows=inventory();print(f'[PROGRESS] {sum(r["passed"] for r in rows)}/50 verified; profile={profile}',flush=True);next_update=time.monotonic()+30
                time.sleep(2)
            for child,stream in workers:stream.close();print(f'[WORKER EXIT] pid={child.pid} code={child.returncode}',flush=True)
            workers=[]
        rows=inventory();passed=sum(r['passed'] for r in rows)
        summary={'passed':passed,'total':50,'complete':passed==50,'failed_episode_ids':[r['episode_id'] for r in rows if not r['passed']],'plan_sha256':digest(a.plan),'balance':plan['balance'],'finished_unix_s':time.time()}
        atomic_json(a.out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
        return 0 if passed==50 else 1
    finally:
        for child,stream in workers:
            if child.poll() is None:
                os.kill(child.pid,signal.SIGINT)
                try:child.wait(40)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait()
            stream.close()

if __name__=='__main__':raise SystemExit(main())
