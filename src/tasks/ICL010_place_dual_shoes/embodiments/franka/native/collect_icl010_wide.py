"""Collect screened wide layouts with independent clean/hard 1..25 episode IDs."""
from pathlib import Path
from collections import deque,Counter
import argparse,csv,fcntl,json,os,shutil,signal,subprocess,sys,time
import h5py
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from franka_config import load_config,save_snapshot
from collect_icl010_layout50 import accepted,digest,atomic_json,RUNTIME
from export_icl010_episode import link_or_copy
from prepare_icl010_wide import angular_distance,layout_visible,segment_distance
DEFAULT_PLAN=HERE.parent/'out/ICL010_wide_layout50_plan_v2/plan.json'

def key(e):return f'{e["split"]}:{e["episode_id"]}'

def validate_plan(path):
    p=json.loads(path.read_text());assert p['version']==2 and p['shoe_assets_swapped']
    common=load_config();frozen=load_config(p['franka_config']);assert common['_sha256']==frozen['_sha256']==p['franka_config_sha256']
    assert p['fps']==30 and abs(p['physics_dt_s']-1/300)<1e-12
    assert len(p['episodes'])==50 and len({key(e) for e in p['episodes']})==50
    for split in ('clean','hard'):assert sorted(e['episode_id'] for e in p['episodes'] if e['split']==split)==list(range(1,26))
    for e in p['episodes']:
        assert digest(e['config'])==e['config_sha256'];sc=yaml.safe_load(Path(e['config']).read_text())
        assert sc['collection_plan']['episode_id']==e['episode_id'] and sc['collection_plan']['split']==e['split']
        assert sc['objects']==e['objects'] and sc['collection_plan']['collection_id']==e['collection_id']
        assert Path(sc['objects']['left']['usd']).name=='right.usda' and Path(sc['objects']['right']['usd']).name=='left.usda'
        assert layout_visible(sc,sc['objects']) and e['validation']['ik_checked']
        for o in sc['objects'].values():
            assert Path(o['usd']).is_file() and .1799<=np.linalg.norm(np.array(o['pos'][:2])-o['target_position'][:2])<=.5001
            assert 39.99<=angular_distance(o['yaw_deg'],o['target_yaw_deg'])<=170.01
        objs=sc.get('distractors',[]);assert len(objs)==(3 if e['split']=='hard' else 0)
        for obj in objs:
            assert Path(obj['usd']).is_file()
            for shoe in sc['objects'].values():assert segment_distance(obj['pos_xy_m'],shoe['pos'][:2],shoe['target_position'][:2])>=.20+obj['radius_xy_m']+.059
    assert sorted(Counter(e['table_style'] for e in p['episodes'] if e['split']=='hard').values())==[4,4,4,4,4,5]
    assert sorted(Counter(e['light'] for e in p['episodes'] if e['split']=='hard').values())==[8,8,9]
    return p,frozen

def verified(source,e,p):
    ok,error=accepted(source,e,p)
    if not ok:return False,error
    try:
        r=json.loads((source/'result.json').read_text());sc=yaml.safe_load((source/'scene_config_used.yml').read_text())
        assert sc['objects']==e['objects'] and r['collection_plan']['collection_id']==e['collection_id']
        assert r['collection_plan']['split']==e['split'] and r['table_appearance']['style']==e['table_style']
        assert r['clutter_validation']['minimum_shoe_pair_xy_gap_m']>=.05
        assert r['clutter_validation']['shoe_pair_checked_observations']>0
        stem=f'ICL010_episode_{e["episode_id"]:03d}'
        with h5py.File(source/stem/(stem+'.hdf5'),'r') as f:
            assert f.attrs['episode_id']==e['episode_id'] and f.attrs['layout_id']==e['episode_id']
            assert f.attrs['split']==e['split'] and f.attrs['collection_id']==e['collection_id']
        if e['split']=='hard':
            assert np.allclose(r['light_stage_readback']['color_rgb'],sc['hard_randomization']['lighting']['color_rgb'],atol=1e-5)
            assert sorted(r['clutter_settled_positions_m'])==sorted(e['clutter_names'])
        return True,''
    except Exception as ex:return False,f'{type(ex).__name__}: {ex}'

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--plan',type=Path,default=DEFAULT_PLAN)
    ap.add_argument('--out',type=Path,default=HERE.parent/'out/ICL010_wide_layout50_v2')
    ap.add_argument('--gpus',nargs='+',type=int,default=[3,6]);ap.add_argument('--select',nargs='+',help='Examples: clean:1 hard:1')
    ap.add_argument('--attempts',type=int,default=3);ap.add_argument('--run',action='store_true');a=ap.parse_args()
    p,frozen=validate_plan(a.plan);assert 1<=len(a.gpus)<=2 and len(a.gpus)==len(set(a.gpus)) and a.attempts>0
    selected=[e for e in p['episodes'] if not a.select or key(e) in a.select]
    if a.select:assert len(selected)==len(set(a.select)),'Unknown or duplicate split-local episode selection'
    print(f'PASS: wide layouts, swapped assets, split-local numbering; selected {len(selected)}/50',flush=True)
    if not a.run:return 0
    a.out.mkdir(parents=True,exist_ok=True);lock=(a.out/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=list(dict.fromkeys(RUNTIME+['prepare_icl010_wide.py','collect_icl010_wide.py','assets/visibility_hull.npy']))
    manifest={'plan_sha256':digest(a.plan),'runtime_sha256':{n:digest(HERE/n) for n in files},'franka_config_sha256':frozen['_sha256'],'numbering':'clean1..25, hard1..25','xy_quality_limit_m':.015,'max_concurrency':2}
    mp=a.out/'collection_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Code or plan changed; preserve this version and use a new output root'
    else:
        atomic_json(mp,manifest);save_snapshot(a.out,frozen);snapshot=a.out/'runtime_source';snapshot.mkdir()
        for name in files:
            dest=snapshot/('common_franka_config.py' if name.startswith('../') else name);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(HERE/name,dest)
    def success(e):
        folder=a.out/'raw'/e['split']
        return next((q for q in sorted(folder.glob(f'episode_{e["episode_id"]:03d}_attempt_*')) if q.is_dir() and verified(q,e,p)[0]),None)
    def publish(source,e):
        stem=f'ICL010_episode_{e["episode_id"]:03d}';dest=a.out/'episodes'/e['split']/stem
        if dest.exists():return
        dest.parent.mkdir(parents=True,exist_ok=True);stage=dest.with_name('.'+dest.name+'.partial')
        shutil.copytree(source/stem,stage,copy_function=link_or_copy)
        for name in ['franka_config_input.yml','franka_config_used.yml','gpu_launch.json','process_shutdown.json']:
            if (source/name).exists():shutil.copyfile(source/name,stage/name)
        atomic_json(stage/'collection_validation.json',{'dataset_accepted':True,'split':e['split'],'episode_id':e['episode_id'],'collection_id':e['collection_id'],'xy_quality_limit_m':.015,'source_recording':str(source),'source_result_sha256':digest(source/'result.json'),'plan_sha256':digest(a.plan)})
        stage.rename(dest)
    def status():
        rows=[]
        for e in p['episodes']:
            source=success(e);row={k:e[k] for k in ('split','episode_id','collection_id','table_style','light')};row.update(passed=source is not None,source=str(source) if source else '')
            if source:
                publish(source,e);r=json.loads((source/'result.json').read_text());row.update(frames=r['episode_bundle']['observation_frames'],speed_profile=r['speed_profile'],evaluation=r['evaluation'])
            rows.append(row)
        atomic_json(a.out/'collection_status.json',rows)
        with (a.out/'collection_status.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['split','episode_id','collection_id','table_style','light','passed','source','frames','speed_profile'],extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        count=sum(r['passed'] for r in rows);atomic_json(a.out/'progress.json',{'passed':count,'total':50,'clean_passed':sum(r['passed'] for r in rows if r['split']=='clean'),'hard_passed':sum(r['passed'] for r in rows if r['split']=='hard'),'updated_unix_s':time.time()})
        return count
    pending=deque((e,0) for e in selected if not success(e));running={};failures=[];next_status=0
    try:
        while pending or running:
            for gpu,job in list(running.items()):
                proc=job['proc'];source=job['source'];ready=source/'shutdown_ready.json';now=time.monotonic();rc=proc.poll()
                if ready.exists() and job['ready_at'] is None:job['ready_at']=now
                if rc is None and ((job['ready_at'] is not None and now-job['ready_at']>15) or now-job['started']>1800):
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(15)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    rc=proc.returncode
                    atomic_json(source/'process_shutdown.json',{'observed_returncode':rc,'reason':'post_export_cleanup_timeout' if ready.exists() else 'episode_timeout','data_acceptance_requires_independent_checks':True})
                if rc is None:continue
                job['stream'].close();e=job['entry'];ok,error=verified(source,e,p)
                print(f'[RESULT] {key(e)} profile={job["profile"]} passed={ok} process_rc={rc} {error}',flush=True)
                if ok:publish(source,e)
                elif job['attempt']+1<a.attempts:pending.append((e,job['attempt']+1))
                else:failures.append({'episode':key(e),'error':error,'source':str(source)})
                del running[gpu]
            for gpu in a.gpus:
                if not pending or gpu in running:continue
                if shutil.disk_usage(a.out).free<20*1024**3:raise RuntimeError('Less than20GiB output space; stopping without deleting files')
                mem={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
                if mem['MemAvailable']<24*1024**2:continue
                query=subprocess.run(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                if query.returncode:continue
                free,util=map(int,query.stdout.strip().split(','))
                if free<32768 or util>30:continue
                e,attempt=pending.popleft();folder=a.out/'raw'/e['split'];folder.mkdir(parents=True,exist_ok=True)
                old=[int(q.name.rsplit('_',1)[-1]) for q in folder.glob(f'episode_{e["episode_id"]:03d}_attempt_*') if q.is_dir() and q.name.rsplit('_',1)[-1].isdigit()]
                source=folder/f'episode_{e["episode_id"]:03d}_attempt_{max(old,default=0)+1:03d}';profile='balanced' if attempt==0 else 'cautious'
                cache=folder/f'.kit_cache_gpu{gpu}';seed_cache=HERE.parent/'out/ICL010_layout50_30fps_final/balanced_gpu6/.kit_cache_gpu6'
                if not cache.exists() and seed_cache.exists():shutil.copytree(seed_cache,cache,symlinks=True)
                command=[sys.executable,'-u',str(HERE/'run_icl010.py'),'--config',e['config'],'--franka-config',p['franka_config'],'--table-style',e['table_style'],'--gpu',str(gpu),'--episode-id',str(e['episode_id']),'--seed',str(e['seed']),'--out',str(source),'--motion-backend','curobo','--speed-profile',profile]
                stream=source.with_suffix('.log').open('w');proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                running[gpu]={'proc':proc,'stream':stream,'source':source,'entry':e,'profile':profile,'attempt':attempt,'started':time.monotonic(),'ready_at':None};print(f'[RUN] {key(e)} GPU{gpu} {profile} -> {source}',flush=True)
            if time.monotonic()>next_status:
                count=status();print(f'[PROGRESS] {count}/50 verified; active={len(running)} queued={len(pending)}',flush=True);next_status=time.monotonic()+30
            time.sleep(1)
        count=status();summary={'complete':count==50,'passed':count,'total':50,'selected':len(selected),'selected_complete':all(success(e) for e in selected),'failures':failures,'numbering':'clean1..25; hard1..25','plan_sha256':digest(a.plan)};atomic_json(a.out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
        return 0 if summary['selected_complete'] else 1
    finally:
        for job in running.values():
            if job['proc'].poll() is None:
                os.killpg(job['proc'].pid,signal.SIGTERM)
                try:job['proc'].wait(20)
                except subprocess.TimeoutExpired:os.killpg(job['proc'].pid,signal.SIGKILL);job['proc'].wait()
            job['stream'].close()

if __name__=='__main__':raise SystemExit(main())
