"""Validate frozen proposals, run clean/hard pilots, then resume serial collection."""
import argparse, csv, fcntl, hashlib, json, os, signal, subprocess, sys, time, shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEFAULT=HERE.parent/'out/ICL010_layout50_plan_30fps/plan.json'
CAMERAS=['cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front']
VIDEOS=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']
RUNTIME=['icl010_grasp_transform.py','collect_icl010_layout50.py','icl010_speed.py','run_icl010.py','icl010_motion.py','icl010_clutter.py','export_icl010_episode.py','icl010_parquet.py','icl010_observation_trace.py','t04_action_clock.py','t04_launch.py','icl010_target_regions.py','franka_curobo_reference.yml','task_spec.py','icl010_output.py','icl010_asset_paths.py','../../franka_config/__init__.py','assets/left.usda','assets/right.usda','assets/base_color.png']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def validate_plan(path):
    import yaml
    from collections import Counter
    plan=json.loads(path.read_text());assert plan['fps']==30
    assert digest(plan['franka_config'])==plan['franka_config_sha256'],'Frozen public configuration changed'
    assert [e['episode_id'] for e in plan['episodes']]==list(range(1,51))
    assert Counter(e['split'] for e in plan['episodes'])=={'clean':25,'hard':25}
    assert sorted(Counter(e['table_style'] for e in plan['episodes'][25:]).values())==[4,4,4,4,4,5]
    assert sorted(Counter(e['light'] for e in plan['episodes'][25:]).values())==[8,8,9]
    unique=set()
    for e in plan['episodes']:
        assert digest(e['config'])==e['config_sha256'],e['config']
        sc=yaml.safe_load(Path(e['config']).read_text());assert sc['cameras']['fps']==30
        assert sc['collection_plan']['common_config_sha256']==plan['franka_config_sha256']
        assert sc['motion']['backend']=='curobo' and e['validation']['ik_checked']
        layout=json.dumps(sc['objects'],sort_keys=True);assert layout not in unique;unique.add(layout)
        for spec in sc['objects'].values():assert Path(spec['usd']).is_file()
        clutter=sc.get('distractors',[]);assert len(clutter)==(3 if e['split']=='hard' else 0)
        for obj in clutter:
            assert Path(obj['usd']).is_file();r=obj['radius_xy_m'];x,y=obj['pos_xy_m']
            assert y-r>=.1899 and y+r<=.4101 and abs(x)+r<.88
            for other in clutter:
                if other is obj:continue
                assert ((x-other['pos_xy_m'][0])**2+(y-other['pos_xy_m'][1])**2)**.5>r+other['radius_xy_m']+.049
        if e['split']=='clean':assert 'hard_randomization' not in sc
    return plan

def accepted(folder,entry,plan):
    """Recheck data contracts; a task-success log alone is insufficient."""
    try:
        import h5py,numpy as np
        report=json.loads((folder/'result.json').read_text())
        assert report['exit_code']==0 and report['independent_task_success'] is True
        assert all(v['xy_error_m']<=.015 for v in report['evaluation']['objects'].values()),'Collection quality gate: shoe XY error exceeds 15mm'
        assert report['motion_backend']=='curobo' and report['video_fps']==30
        assert report['franka_config']['sha256']==plan['franka_config_sha256']
        assert report['collection_plan']['episode_id']==entry['episode_id']
        assert report['camera_validation']['passed'] and report['data_validation']['passed'] and report['episode_bundle']['passed']
        if entry['split']=='hard':assert report['clutter_validation']['passed'] and report['clutter_validation']['checked_observations']>0
        meta=json.loads((folder/'modalities.json').read_text());n=meta['frames'];assert n>2 and meta['fps']==30
        for video in VIDEOS:assert (folder/video).stat().st_size>0
        for camera in CAMERAS:assert report['camera_videos'][camera]['frames']==n
        with h5py.File(folder/f'ICL010_episode_{entry["episode_id"]:03d}'/f'ICL010_episode_{entry["episode_id"]:03d}.hdf5','r') as f:
            assert f.attrs['success'] and f.attrs['frequency']==30 and abs(f.attrs['physics_dt_s']-1/300)<1e-12
            assert f['action'].shape==(n-1,16)
            assert np.allclose(np.diff(f['simulation_timestamps'][:]),1/30,atol=1e-8)
            spans=f['control/observation_interval_ranges'][:];assert np.all(spans[:,1]-spans[:,0]==10)
            for side in ('left','right'):assert f[f'state/{side}_arm_joint_states'].shape==(n,7)
            for camera in CAMERAS:assert len(f[f'vision/{camera}/colors'])==n
        return True,''
    except Exception as exc:return False,f'{type(exc).__name__}: {exc}'

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--plan',type=Path,default=DEFAULT)
    ap.add_argument('--out',type=Path,default=HERE.parent/'out/ICL010_layout50_30fps');ap.add_argument('--gpu',type=int,default=5)
    ap.add_argument('--ids',type=int,nargs='+');ap.add_argument('--run',action='store_true');ap.add_argument('--attempts',type=int,default=2);ap.add_argument('--timeout-seconds',type=int,default=1800)
    ap.add_argument('--auto',action='store_true',help='Run pilots first, then collect remaining episodes only after both pass; retry cautiously on failure')
    ap.add_argument('--speed-profile',choices=['cautious','balanced'],default='cautious')
    a=ap.parse_args()
    if a.auto and a.ids:ap.error('--auto selects all 50 episodes; omit --ids')
    plan=validate_plan(a.plan);print('PASS: 50 unique frozen layouts, balanced styles/RGB, existing clutter assets and offline IK checks',flush=True)
    if not a.run:return 0
    assert a.attempts>0 and a.timeout_seconds>0
    ids=([1,26]+[i for i in range(1,51) if i not in (1,26)]) if a.auto else (a.ids or list(range(1,51)));assert ids and len(ids)==len(set(ids)) and all(1<=i<=50 for i in ids)
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/'collection.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another collector is using this output directory')
    code={name:digest(HERE/name) for name in RUNTIME}
    manifest={'plan_sha256':digest(a.plan),'runtime_sha256':code,'franka_config_sha256':plan['franka_config_sha256'],'speed_policy':{'primary':a.speed_profile,'auto_fallback_cautious':a.auto},'collection_quality_xy_tolerance_m':.015}
    mp=a.out/'collection_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Code or plan changed; use a new output root'
    else:atomic_json(mp,manifest)
    def successes(entry):
        return [p for p in sorted(a.out.glob(f'episode_{entry["episode_id"]:03d}_attempt_*')) if p.is_dir() and accepted(p,entry,plan)[0]]
    if not a.auto and not set(ids)<={1,26}:
        assert all(successes(plan['episodes'][i-1]) for i in (1,26)), 'First run --run --ids 1 26 and inspect both pilots; full collection requires their data checks to pass'
    summary=[];failed=False
    for idx in ids:
        if a.auto and idx not in (1,26) and not all(successes(plan['episodes'][i-1]) for i in (1,26)):
            print('[STOP] Both 30 FPS pilots must pass before bulk collection',flush=True);failed=True;break
        e=plan['episodes'][idx-1];existing=successes(e)
        if existing:
            print(f'[SKIP] {idx:03d} already passed: {existing[-1]}',flush=True);continue
        row={'episode_id':idx,'split':e['split'],'passed':False}
        primary_profile=a.speed_profile
        if a.auto and idx not in (1,26):
            pilot=successes(plan['episodes'][(1 if e['split']=='clean' else 26)-1])[-1]
            primary_profile=json.loads((pilot/'result.json').read_text()).get('speed_profile','cautious')
        for retry in range(a.attempts):
            profile='cautious' if a.auto and retry>0 else primary_profile
            if shutil.disk_usage(a.out).free<20*1024**3:raise RuntimeError('Output filesystem has less than 20 GiB free; collection stopped without deleting data')
            gpu=subprocess.run(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
            if gpu.returncode or int(gpu.stdout.strip())<12288:raise RuntimeError('GPU unavailable or less than 12 GiB free: '+gpu.stdout+gpu.stderr)
            numbers=[int(p.name.rsplit('_',1)[-1]) for p in a.out.glob(f'episode_{idx:03d}_attempt_*') if p.is_dir() and p.name.rsplit('_',1)[-1].isdigit()]
            dest=a.out/f'episode_{idx:03d}_attempt_{max(numbers,default=0)+1:03d}'
            command=[sys.executable,'-u',str(HERE/'run_icl010.py'),'--config',e['config'],'--franka-config',plan['franka_config'],'--table-style',e['table_style'],'--gpu',str(a.gpu),'--episode-id',str(idx),'--seed',str(e['seed']),'--out',str(dest),'--motion-backend','curobo','--speed-profile',profile]
            log=dest.with_suffix('.log');print(f'[RUN] {idx:03d} {e["split"]} -> {dest}; log={log}',flush=True)
            with log.open('w') as stream:
                proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    deadline=time.monotonic()+a.timeout_seconds;next_update=0;shutdown_deadline=None;supervised_code=None
                    while proc.poll() is None:
                        ready=dest/'shutdown_ready.json'
                        if ready.is_file() and shutdown_deadline is None:shutdown_deadline=time.monotonic()+15
                        if shutdown_deadline is not None and time.monotonic()>shutdown_deadline:
                            marker=json.loads(ready.read_text());print('[CLEANUP] Data finalized; terminating only this child after shutdown grace period',flush=True)
                            os.killpg(proc.pid,signal.SIGTERM)
                            try:proc.wait(15)
                            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                            supervised_code=int(marker['exit_code'])
                            atomic_json(dest/'process_shutdown.json',{'reason':'post_export_cleanup_timeout','observed_returncode':proc.returncode,'report_exit_code':supervised_code,'all_managed_writers_closed':marker['all_managed_writers_closed'],'success_requires_independent_bundle_revalidation':True})
                            break
                        if time.monotonic()>deadline:
                            print('[TIMEOUT] Terminating this collector child only',flush=True)
                            os.killpg(proc.pid,signal.SIGTERM)
                            try:proc.wait(20)
                            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                            break
                        if time.monotonic()>next_update:print(f'[WAIT] {idx:03d}: {log}',flush=True);next_update=time.monotonic()+30
                        time.sleep(1)
                    rc=proc.returncode if supervised_code is None else supervised_code
                except BaseException:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(20)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    raise
            ok,error=accepted(dest,e,plan);ok=ok and rc==0
            row.update(passed=ok,output=str(dest),returncode=rc,error=error,speed_profile=profile)
            print(f'[RESULT] {idx:03d}: '+json.dumps(row),flush=True)
            if ok:break
        summary.append(row);failed=failed or not row['passed'];atomic_json(a.out/'latest_run.json',summary)
        if a.auto and idx in (1,26) and not row['passed']:
            print('[STOP] Pilot failed after bounded retries; full collection remains blocked',flush=True);break
    # Inventory includes previous passes and newly collected results.
    inventory=[]
    for e in plan['episodes']:
        found=successes(e);inventory.append({'episode_id':e['episode_id'],'split':e['split'],'passed':bool(found),'output':str(found[-1]) if found else ''})
    atomic_json(a.out/'collection_status.json',inventory)
    with (a.out/'collection_status.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['episode_id','split','passed','output']);writer.writeheader();writer.writerows(inventory)
    print(f'Passed {sum(r["passed"] for r in inventory)}/50; status: {a.out/"collection_status.csv"}')
    return 1 if failed else 0

if __name__=='__main__':raise SystemExit(main())
