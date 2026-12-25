"""Supervised, resumable 75+75 ICL010 shoebox collection without HDF5."""
import argparse, fcntl, hashlib, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
import yaml
from verified_migration import migration_record

HERE=Path(__file__).resolve().parent
OUT=Path('/root/autodl-fs/kangning/icl010_place_dual_shoes_150_20261111')
PLAN=OUT/'plan/plan.json'
VIDEOS=('video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4')
CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front')
PROFILES=('fast','balanced','cautious')
GIB=1024**3
START_HOST_AVAILABLE_GIB=48
STOP_HOST_AVAILABLE_GIB=32
START_GPU_FREE_MIB=12288
STOP_GPU_FREE_MIB=1024
START_CGROUP_REMAINING_GIB=32
STOP_CGROUP_REMAINING_GIB=16
EXPECTED_CHILD_PEAK_GIB=14
ACTIVE_CHILD=None

def stop_with_child(signum,_frame):
    if ACTIVE_CHILD is not None and ACTIVE_CHILD.poll() is None:
        try:os.killpg(ACTIVE_CHILD.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    raise SystemExit(128+signum)

def resource_state(gpu_id):
    uid=os.getuid();rss=0;pending_child_bytes=0
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            lines=(proc/'status').read_text().splitlines()
            fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in lines if line.startswith(('Uid:','VmRSS:'))}
            if int(fields['Uid'].split()[0])==uid:
                proc_rss=int(fields.get('VmRSS','0 kB').split()[0])*1024
                rss+=proc_rss
                if b'run_icl010_public.py' in (proc/'cmdline').read_bytes():
                    pending_child_bytes+=max(0,EXPECTED_CHILD_PEAK_GIB*GIB-proc_rss)
        except (OSError,KeyError,ValueError):continue
    mem={line.split(':',1)[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
    gpu=subprocess.run(['nvidia-smi','-i',str(gpu_id),'--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
    free_gpu=int(gpu.stdout.strip()) if gpu.returncode==0 and gpu.stdout.strip().isdigit() else 0
    max_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text())
    current_bytes=int(Path('/sys/fs/cgroup/memory.current').read_text())
    memory_stat=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    reclaimable=min(current_bytes,int(memory_stat.get('inactive_file','0')))
    effective_remaining=max_bytes-current_bytes+reclaimable
    return {'user_rss_gib':round(rss/GIB,2),'host_available_gib':round(mem['MemAvailable']/GIB,2),
            'gpu_free_mib':free_gpu,'cgroup_raw_remaining_gib':round((max_bytes-current_bytes)/GIB,2),
            'reclaimable_file_cache_gib':round(reclaimable/GIB,2),
            'cgroup_remaining_gib':round(effective_remaining/GIB,2),
            'admission_remaining_gib':round((effective_remaining-pending_child_bytes)/GIB,2)}

def wait_for_resources(gpu_id):
    while True:
        state=resource_state(gpu_id)
        state['disk_free_gib']=round(shutil.disk_usage(OUT).free/GIB,2)
        if (state['host_available_gib']>=START_HOST_AVAILABLE_GIB and
            state['gpu_free_mib']>=START_GPU_FREE_MIB and
            state.get('admission_remaining_gib',state['cgroup_remaining_gib'])>=START_CGROUP_REMAINING_GIB and
            state['disk_free_gib']>=6):return state
        print('[RESOURCE WAIT] '+json.dumps(state),flush=True)
        time.sleep(5)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def validate_plan(plan):
    entries=plan['entries']
    assert plan['episode_count']==150 and plan['fps']==30 and len(entries)==150
    assert sha(plan['franka_config'])==plan['franka_config_sha256']
    assert sha(plan['collection_profile'])==plan['collection_profile_sha256']
    assert [(e['split'],e['episode_id']) for e in entries]==[(s,i) for s in ('clean','hard') for i in range(75)]
    assert sorted(plan['table_style_counts'].values())==[12,12,12,13,13,13]
    assert plan['light_counts']=={'white':37,'red':12,'green':13,'blue':13}
    assert plan['light_counts_by_split']=={'clean':{'white':75},'hard':{'white':37,'red':12,'green':13,'blue':13}}
    assert plan['public_profile_episode_count_override']=={'clean':75,'hard':75}
    assert len(plan['clutter_pool'])==15 and plan['clutter_count_per_hard']==10
    layouts=set()
    for e in entries:
        assert sha(e['config'])==e['config_sha256']
        sc=yaml.safe_load(Path(e['config']).read_text())
        from prepare_icl010_150 import validate_pickup_clearance
        validate_pickup_clearance(sc)
        assert sc['collection_plan']['minimum_pickup_gap_m']==.08 and sc['collection_plan']['maximum_pickup_gap_m']==.10
        assert not e['shoe_assets_swapped']
        assert all(sc['objects'][side]['asset_id']==side and Path(sc['objects'][side]['usd']).stem==side for side in ('left','right'))
        assert sc['objects']['left']['target_position'][1]>sc['objects']['right']['target_position'][1]
        assert sc['collection_plan']['target_row_assignment']=={'left':'far_positive_y','right':'near_negative_y'}
        assert sc['collection_plan']['split']==e['split'] and sc['collection_plan']['episode_id']==e['episode_id']
        assert sc['collection_plan']['light_color']==e['light_color']
        import yaml as _yaml
        public=_yaml.safe_load(Path(plan['collection_profile']).read_text())
        assert sc['lights']['presets'][0]['color_rgb']==public['lighting']['colors'][e['light_color']]
        assert sc['shoebox']['inner_size_xy_m']==[.3,.27]
        assert sc['task']['variant']=='robotwin_place_dual_shoes_shoebox'
        assert len(sc.get('distractors',[]))==(10 if e['split']=='hard' else 0)
        assert all(Path(o['usd']).is_file() and o['scale']==[1.,1.,1.] for o in sc.get('distractors',[]))
        assert all(Path(o['usd']).is_file() for o in sc['objects'].values())
        key=json.dumps(sc['objects'],sort_keys=True)
        assert key not in layouts;layouts.add(key)
    return entries

def accepted(folder,e,plan):
    try:
        if not folder.exists():
            record=migration_record(folder)
            assert record is not None
            assert record['episode_id']==e['episode_id'] and record['split']==e['split']
            for key in ('franka_config_sha256','collection_profile_sha256','shared_resources_sha256'):
                assert record[key]==plan[key]
            return True,'verified migration to '+record['destination']
        report=json.loads((folder/'result.json').read_text())
        ready=json.loads((folder/'shutdown_ready.json').read_text())
        assert ready['exit_code']==0 and ready['all_managed_writers_closed']
        assert report['exit_code']==0 and report['status']=='completed'
        assert report['robot_task_success'] and report['independent_task_success']
        assert report['evaluation']['success'] and report['shoebox_containment']['success']
        assert report['home_return']['passed'] and report['evaluation']['home_success']
        assert report['home_return_order']==['left','right']
        assert report['evaluation']['static_success'] and report['evaluation']['clutter_success']
        assert report['camera_validation']['passed'] and report['data_validation']['passed']
        assert report['independent_storage_validation']['passed']
        assert json.loads((folder/'modalities.json').read_text())['dataset_schema_version']=='franka_shared_synchronized_v2'
        assert (folder/'storage_validation.json').is_file() and (folder/'validation.json').is_file()
        assert (folder/'layout.json').is_file() and (folder/'shared_resources_used.json').is_file()
        visibility=report['initial_head_visibility']
        assert visibility['passed'] and len(visibility['objects'])==(12 if e['split']=='hard' else 2)
        assert report['episode_bundle']['passed'] and report['episode_bundle']['hdf5'] is False
        assert report['motion_backend']=='curobo' and report['video_fps']==30
        assert abs(report['physics_dt_s']-.004)<1e-12
        assert report['public_collection_profile_sha256']==plan['collection_profile_sha256']
        assert (folder/'franka_collection_profile_input.yml').is_file()
        assert sha(folder/'franka_collection_profile_input.yml')==plan['collection_profile_sha256']
        assert report['camera_stand']['style']=='level_table_native_flat_base'
        assert abs(report['camera_stand']['base_bottom_z_m']-.765)<1e-6
        assert report['franka_config']['sha256']==plan['franka_config_sha256']
        assert report['shared_resources']['sha256']==plan['shared_resources_sha256']
        assert report['collection_plan']['episode_id']==e['episode_id']
        assert report['collection_plan']['split']==e['split']
        assert report['table_appearance']['style']==e['table_style']
        n=report['data_validation']['frames'];assert n>100
        assert all(report['camera_videos'][c]['frames']==n for c in CAMERAS)
        assert all((folder/v).is_file() and (folder/v).stat().st_size>10000 for v in VIDEOS)
        assert not list(folder.rglob('*.hdf5')) and not list(folder.rglob('*.h5'))
        expected=yaml.safe_load(Path(e['config']).read_text())['lights']['presets'][0]['color_rgb']
        assert all(abs(a-b)<1e-4 for a,b in zip(report['light_stage_readback']['color_rgb'],expected))
        if e['split']=='hard':
            assert report['clutter_validation']['passed']
            assert report['clutter_validation']['checked_observations']>0
            assert report['table_appearance']['style']!='clean'
        else:assert report['table_appearance']['style']=='clean'
        return True,''
    except Exception as exc:return False,f'{type(exc).__name__}: {exc}'

def run_child(command,dest,log,timeout,gpu_id):
    # Serialize launches and reserve peak memory for children still initializing.
    # The lock is released after 15 seconds, while the episode continues running.
    with (OUT/'icl010_recollection_attempts/resource-admission.lock').open('a') as admission:
        fcntl.flock(admission,fcntl.LOCK_EX)
        wait_for_resources(gpu_id)
        return _run_child(command,dest,log,timeout,gpu_id,admission)

def _run_child(command,dest,log,timeout,gpu_id,admission):
    global ACTIVE_CHILD
    with log.open('w') as stream:
        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        ACTIVE_CHILD=proc
        deadline=time.monotonic()+timeout;ready_since=None;last_resource_check=0
        launch_lock_until=time.monotonic()+15;launch_locked=True
        while proc.poll() is None:
            if launch_locked and time.monotonic()>=launch_lock_until:
                fcntl.flock(admission,fcntl.LOCK_UN);launch_locked=False
            ready=dest/'shutdown_ready.json'
            if ready.is_file():
                if ready_since is None:ready_since=time.monotonic()
                if time.monotonic()-ready_since>12:
                    marker=json.loads(ready.read_text())
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(10)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    write_json(dest/'process_shutdown.json',{'reason':'Isaac post-writer shutdown timeout',
                        'child_returncode':proc.returncode,'report_exit_code':marker['exit_code'],
                        'writers_closed':marker['all_managed_writers_closed']})
                    return marker['exit_code']
            if time.monotonic()>deadline:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(20)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                return 124
            if time.monotonic()-last_resource_check>=5:
                last_resource_check=time.monotonic();state=resource_state(gpu_id)
                if (state['host_available_gib']<=STOP_HOST_AVAILABLE_GIB or state['cgroup_remaining_gib']<=STOP_CGROUP_REMAINING_GIB or
                    state['gpu_free_mib']<=STOP_GPU_FREE_MIB or shutil.disk_usage(OUT).free<=5*GIB):
                    print('[RESOURCE STOP] '+json.dumps(state),flush=True)
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(20)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    return 75
            time.sleep(1)
        ACTIVE_CHILD=None
        return proc.returncode

def run_resumable_child(command,dest,log,timeout,gpu_id):
    """Retry the same attempt after a resource stop, preserving partial output."""
    while True:
        rc=run_child(command,dest,log,timeout,gpu_id)
        if rc!=75:return rc
        print('[RESOURCE PAUSE] Waiting before retrying '+str(dest),flush=True)
        wait_for_resources(gpu_id)
        recovery=1
        while (dest.parent/(dest.name+f'.resource-stop-{recovery:03d}')).exists():
            recovery+=1
        archive=dest.parent/(dest.name+f'.resource-stop-{recovery:03d}')
        if dest.exists():dest.rename(archive)
        if log.exists():log.rename(log.with_name(log.name+f'.resource-stop-{recovery:03d}'))
        print('[RESOURCE RESUME] Retrying '+str(dest),flush=True)

def main():
    global OUT
    signal.signal(signal.SIGTERM,stop_with_child)
    signal.signal(signal.SIGINT,stop_with_child)
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--plan',type=Path,default=PLAN)
    ap.add_argument('--gpu',type=int,default=1)
    ap.add_argument('--pilot-only',action='store_true')
    ap.add_argument('--all',action='store_true')
    ap.add_argument('--split',choices=('clean','hard','all'),default='all')
    ap.add_argument('--timeout-seconds',type=int,default=1800)
    ap.add_argument('--continue-on-failure',action='store_true',
                    help='Continue collection after representative episodes fail')
    ap.add_argument('--shard-index',type=int,default=0,
                    help='Run one zero-based shard of the selected episodes')
    ap.add_argument('--shard-count',type=int,default=1,
                    help='Number of disjoint episode shards')
    args=ap.parse_args()
    OUT=args.out
    if args.pilot_only==args.all:ap.error('Choose exactly one of --pilot-only or --all')
    if args.shard_count<1 or not 0<=args.shard_index<args.shard_count:
        ap.error('--shard-index must be within [0, --shard-count)')
    plan=json.loads(args.plan.read_text());entries=validate_plan(plan)
    roots={split:OUT/('icl010_'+split) for split in ('clean','hard')}
    for root in roots.values():root.mkdir(parents=True,exist_ok=True)
    attempts=OUT/'icl010_recollection_attempts';attempts.mkdir(exist_ok=True)
    lock_name=('collection.lock' if args.shard_count==1 else
               f'collection.shard-{args.shard_index}-of-{args.shard_count}.lock')
    lock=(attempts/lock_name).open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('ICL010 collector is already running')
    manifest={'plan':str(args.plan.resolve()),'plan_sha256':sha(args.plan),'runner_sha256':sha(HERE/'run_icl010_public.py'),
              'speed_sha256':sha(HERE/'icl010_speed.py'),'collection_profile_sha256':plan['collection_profile_sha256'],'franka_config_sha256':plan['franka_config_sha256'],
              'format':'five_mp4_plus_synchronized_parquet_no_hdf5','fps':30,'numbering':'clean0..74;hard0..74'}
    for root in roots.values():
        path=root/'collection_manifest.json'
        if path.exists():assert json.loads(path.read_text())==manifest,'Manifest changed; use a new collection root'
        else:write_json(path,manifest)
    selected=([entries[0],entries[75],entries[1]] if args.pilot_only else entries)
    if args.split!='all':selected=[e for e in selected if e['split']==args.split]
    if args.shard_count>1:
        selected=[e for position,e in enumerate(selected) if position%args.shard_count==args.shard_index]
    fail_count=0
    for e in selected:
        split=e['split'];index=e['episode_id'];final=roots[split]/f'episode_{index:03d}'
        if final.is_dir() or (final.parent/('.'+final.name+'.migrated.json')).is_file():
            ok,why=accepted(final,e,plan)
            if not ok:raise RuntimeError(f'Existing episode invalid {final}: {why}')
            print('[SKIP] validated '+str(final),flush=True);continue
        for attempt,profile in enumerate(PROFILES,1):
            state=wait_for_resources(args.gpu)
            print('[RESOURCE START] '+json.dumps(state),flush=True)
            split_attempts=attempts/split
            split_attempts.mkdir(exist_ok=True)
            dest=split_attempts/f'episode_{index:03d}_attempt_{attempt:02d}'
            if dest.exists():
                # A previous interrupted run is not a complete episode.
                d=dest/'result.json'
                if d.is_file():
                    summary=json.loads(d.read_text());write_json(roots[split]/f'failed_{index:03d}_attempt_{attempt:02d}.json',summary)
                shutil.rmtree(dest)
            log=split_attempts/f'episode_{index:03d}_attempt_{attempt:02d}.log'
            # The collector performs host, cgroup, user RSS, GPU and FS checks
            # before launch and monitors host/cgroup/FS pressure while running.
            # Do not wait on the separate shared initialization lock.
            command=[sys.executable,'-u',str(HERE/'run_icl010_public.py'),'--config',e['config'],
                     '--franka-config',plan['franka_config'],'--franka-resources',plan['shared_resources'],'--collection-profile',plan['collection_profile'],
                     '--table-style',e['table_style'],
                     '--gpu',str(args.gpu),'--graphics-gpu',str(args.gpu),
                     '--episode-id',str(index),'--seed',str(e['seed']),
                     '--out',str(dest),'--motion-backend','curobo','--speed-profile',profile]
            print(f'[RUN] {split} {index:03d} profile={profile} gpu={args.gpu} -> {dest}',flush=True)
            rc=run_resumable_child(command,dest,log,args.timeout_seconds,args.gpu)
            ok,reason=accepted(dest,e,plan) if dest.is_dir() else (False,'No run directory')
            if ok and rc==0:
                os.replace(dest,final)
                print(f'[PASS] {split} {index:03d} -> {final}',flush=True)
                break
            failure={'split':split,'episode_id':index,'attempt':attempt,'profile':profile,'returncode':rc,
                     'reason':reason,'log':str(log)}
            if dest.is_dir() and (dest/'result.json').is_file():
                report=json.loads((dest/'result.json').read_text());failure['task_error']=report.get('error')
                write_json(roots[split]/f'failed_{index:03d}_attempt_{attempt:02d}.json',report)
                shutil.rmtree(dest)
            with (attempts/'failures.jsonl').open('a') as f:f.write(json.dumps(failure)+'\n')
            print('[FAIL] '+json.dumps(failure),flush=True)
        else:
            fail_count+=1
            if e in (entries[0],entries[75],entries[1]) and not args.continue_on_failure:
                print('[STOP] Representative pilot did not pass; inspect before bulk collection',flush=True)
                break
        status_lock=(attempts/'collection-status.lock').open('a')
        fcntl.flock(status_lock,fcntl.LOCK_EX)
        try:
            for sp,root in roots.items():
                valid=[]
                for entry in entries:
                    if entry['split']!=sp:continue
                    path=root/f'episode_{entry["episode_id"]:03d}'
                    ok,_=accepted(path,entry,plan)
                    valid.append({'episode_id':entry['episode_id'],'passed':ok,'directory':str(path) if ok else None})
                write_json(root/'collection_status.json',{'split':sp,'passed':sum(x['passed'] for x in valid),
                    'total':75,'episodes':valid})
        finally:
            fcntl.flock(status_lock,fcntl.LOCK_UN)
            status_lock.close()
    print('[SUMMARY] '+json.dumps({sp:json.loads((root/'collection_status.json').read_text())['passed'] for sp,root in roots.items() if (root/'collection_status.json').exists()}),flush=True)
    return 1 if fail_count else 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except OSError as exc:
        if getattr(exc,'errno',None)==28:
            print('[PAUSED] FS became full during collection; inspect partial attempt',flush=True)
            raise SystemExit(75)
        raise
