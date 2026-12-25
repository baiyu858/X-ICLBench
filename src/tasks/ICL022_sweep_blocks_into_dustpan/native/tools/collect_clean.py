"""Resume verified clean collection with up to four physical GPUs."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
from datetime import datetime
from itertools import count
import fcntl
import hashlib
import json
import os
import math
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

from validate_clean import CAMERAS, check, planned_front_contact, sha
from audit_sweep_motion import MOTION_PROTOCOL
from initial_frame_audit import START_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'datasets/clean'
REPORT = ROOT/'reports/clean_batch'
LOCK = threading.Lock()
ADMISSION_LOCK = threading.Lock()
RECENT_LAUNCHES = {}
# Keep room for active recordings and the native shader cache. The compact
# depth writer writes directly to its final Parquet file.
DISK_RESERVE_GIB = (2.25,3.5)


class TransientWorkerError(RuntimeError):
    """The process exited before a physical or capture result was available."""


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix('.new')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def gpu_memory():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                   '--format=csv,noheader,nounits'], text=True, timeout=15)
    return dict(tuple(map(int, line.split(','))) for line in rows.splitlines())


def host_memory():
    with open('/proc/meminfo') as stream:
        for line in stream:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024**2
    raise RuntimeError('MemAvailable unavailable')


def existing_task_worker(gpu, slot):
    lock_path = ROOT/'cache'/f'gpu{gpu}_slot{slot}'/'worker.lock'
    try:
        with lock_path.open('rb') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            argv = (entry/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            if not argv or not argv[0].endswith(b'/bin/python') or b'--gpu' not in argv:
                continue
            if not any(Path(os.fsdecode(arg)).name in ('collect_episode.py','human_sweep_expert.py',
                       'collect_pair.py','replay_bundle.py','diagnose_lip.py','smoke.py',
                       'probe_reused_scene.py')
                       for arg in argv):
                continue
            if os.readlink(entry/'cwd') != str(ROOT):
                continue
            if int(argv[argv.index(b'--gpu')+1]) != gpu:
                continue
            environment = (entry/'environ').read_bytes().split(b'\0')
            target = next((arg.split(b'=')[1] for arg in environment
                           if arg.startswith(b'ICL022_WORKER_SLOT=')),b'0')
            if int(target) == slot:
                return True
        except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError, ValueError):
            continue
    return False


def admit(gpu, slot, stop, min_gpu_mib, host_gib, *, last_episode_work=False):
    waiting_for_space = False
    disk_reserve = 1.5 if last_episode_work and not slot else DISK_RESERVE_GIB[bool(slot)]
    while not stop.is_set():
        free = shutil.disk_usage(ROOT).free
        if free < disk_reserve*1024**3:
            if not waiting_for_space:
                print(f'{now()} GPU {gpu} slot {slot} waiting for {disk_reserve:g} GiB of write space',flush=True)
                waiting_for_space = True
            stop.wait(20)
            continue
        try:
            free_gpu = gpu_memory().get(gpu,0)
        except subprocess.SubprocessError:
            stop.wait(20)
            continue
        with ADMISSION_LOCK:
            now_monotonic = time.monotonic()
            for worker,started in list(RECENT_LAUNCHES.items()):
                if now_monotonic-started>=60:
                    del RECENT_LAUNCHES[worker]
            reserve_gib = 6*sum(worker!=(gpu,slot) for worker in RECENT_LAUNCHES)
            if (not existing_task_worker(gpu,slot) and free_gpu>=min_gpu_mib
                    and host_memory()>=host_gib+reserve_gib):
                RECENT_LAUNCHES[gpu,slot] = now_monotonic
                return
        stop.wait(20)
    raise InterruptedError('operator requested stop')


def avoid_initial_pan_overlap(poses,name,dx,dy):
    center = poses['broom_shovel']['position_m']
    yaw = poses['broom_shovel']['yaw_rad']
    cosine,sine = math.cos(yaw),math.sin(yaw)
    x,y = poses[name]['position_m']
    for scale in (1.,.75,.5,.25):
        delta_x = x+scale*dx-center[0]
        delta_y = y+scale*dy-center[1]
        along = delta_x*cosine+delta_y*sine
        cross = -delta_x*sine+delta_y*cosine
        inside_tray = -.085<along<.079 and abs(cross)<.087
        inside_handle = -.139<along<-.065 and abs(cross)<.028
        if not inside_tray and not inside_handle:
            return scale*dx,scale*dy
    return None


def recorded_layout_options(adjustment):
    if not adjustment:
        return []
    options = ['--layout-shift-m',*map(str,adjustment['translation_m'][:2]),
               '--prior-unreachable',str(ROOT/adjustment['prior_result'])]
    if adjustment.get('object'):
        options += ['--layout-object',adjustment['object']]
    if adjustment.get('pan_yaw_deg'):
        options += ['--layout-pan-yaw-deg',str(adjustment['pan_yaw_deg'])]
    if adjustment.get('broom_yaw_deg'):
        options += ['--layout-broom-yaw-deg',str(adjustment['broom_yaw_deg'])]
    return options


def prior_contact_profile(data):
    error = str(data.get('error',''))
    first_contact = error.startswith('RuntimeError: No plan remains in the measured bristle band')
    swept = {move['cube'] for move in data.get('measured_sweep_motion',[])
             if move['front_samples']>=4 and move['target_travel_m']>.006}
    height_rejection = 'Measured bristles lifted above the block contact band' in error
    if not data.get('pan_follow') or not (first_contact or len(swept)>=2 or (swept and height_rejection)):
        return None
    grip = data.get('grip_at_x')
    pitches = data.get('grasp_pitches')
    if grip is None or not pitches:
        return None
    options = ['--grip-at-x',str(grip),'--grasp-pitches',*map(str,pitches)]
    if data.get('near_sweep_first','planned_sweep_order' not in data):
        options += ['--near-sweep-first']
    pan_pitches = data.get('pan_grasp_pitches')
    if pan_pitches:
        options += ['--pan-grasp-pitches',*map(str,pan_pitches)]
    return options+recorded_layout_options(data.get('layout_adjustment'))


def choose_physics(row, variant, previous, human_technique=False):
    profile = ['--asset-profile','beveled']
    if human_technique and row['index']==30 and variant not in (30,38,46,54,55,62):
        variant = (30,38,46,54,55,62)[variant%6]
    archived = ROOT/'reports/motion_quality/before_fix'/f"episode_{row['index']:03d}"/'result.json'
    if human_technique and archived.is_file() and variant in (1,2,3):
        # Keep the grasp and source layout that were already physically reachable.
        recorded = read(archived)
        reference_path = Path(recorded['replay'])/'result.json'
        reference_path.resolve().relative_to(ROOT)
        reference = {**recorded,**read(reference_path)}
        profile += recorded_layout_options(reference.get('layout_adjustment'))
        pan_pitches = ((68,80,55),(80,68,55),(72,62,82))[variant-1]
        grip_pitches = reference.get('grasp_pitches') or recorded.get('grasp_pitches')
        if grip_pitches:
            profile += ['--grasp-pitches',*map(str,grip_pitches)]
        return profile+['--grip-at-x',str(reference['grip_at_x']),
                        '--pan-grasp-pitches',*map(str,pan_pitches)]
    prior_pan_lift_failed = False
    if previous is not None and (variant%3 != 2 or human_technique):
        data = read(previous)
        if human_technique and row['index']==30 and variant in (30,38,46,54,55,62):
            for attempt in sorted((REPORT/'human_attempts').glob('030_*/physics/result.json'),reverse=True):
                observed = read(attempt)
                adjustment = observed.get('layout_adjustment') or {}
                if (adjustment.get('object')=='broom_shovel' and observed.get('pan_hold')
                        and set(observed.get('technique',{}).get('acquired',{}))=={'brush','pan'}):
                    data = observed
                    if variant in (54,55,62):
                        yaw = -10. if variant==62 else -12.
                        new_adjustment = dict(adjustment,translation_m=[-.072,-.019,0.],
                                              pan_yaw_deg=yaw)
                        order = ['--near-sweep-first'] if variant==55 else []
                        return profile+order+recorded_layout_options(new_adjustment)+[
                            '--pan-grasp-pitches','68','55','80','--grip-at-x','-.036',
                            '--grasp-pitches','62','55','47','73']
                    break
        if human_technique and variant%4==3:
            label = f"{row['index']:03}"
            candidates = (REPORT/'human_attempts').glob(f'{label}_*/physics/result.json')
            best = None
            for candidate in sorted(candidates,reverse=True):
                earlier = read(candidate)
                if (not earlier.get('result_complete') or earlier.get('success')
                        or earlier.get('technique',{}).get('profile')!='human_bimanual_sweep_v1'
                        or earlier.get('technique',{}).get('motion_profile')!='fast_transit_v1'):
                    continue
                previous_contact = prior_contact_profile(earlier)
                if previous_contact is not None:
                    pushes = [move for move in earlier.get('measured_sweep_motion',[])
                              if move['front_samples']>=4 and move['target_travel_m']>.006]
                    seated = {event['cube'] for event in earlier['technique'].get('swept',[])}
                    dispersed = sum(abs(event['cube_after_local'][1])>.065
                                    for event in earlier.get('pan_stroke_checks',[]))
                    score = len(seated),-dispersed,len({move['cube'] for move in pushes})
                    if best is None or score>best[0]:
                        best = score,previous_contact
                        if len(seated)==3:
                            break
            if best is not None:
                return profile+best[1]
        prior_pan_lift_failed = any('lift the dustpan clear' in item['error']
                                    for item in data.get('human_sweep_retries',[]))
        failure = str(data.get('error','')).lower()
        adjustment = data.get('layout_adjustment') or {}
        acquired = data.get('technique',{}).get('acquired',{})
        if (human_technique and variant%4==2 and adjustment.get('object')=='broom_shovel'
                and data.get('pan_hold') and set(acquired)=={'brush','pan'}):
            # Keep a real dustpan pickup that worked and let this variant
            # use a different brush grip for the subsequent strokes.
            profile += recorded_layout_options(adjustment)
        elif any(word in failure for word in ('unreachable','curobo','staging position','sweep route',
                                            'grasp_pan: tracking','dustpan holding attempt',
                                            'no plan remains in the measured bristle band')):
            layout = read(ROOT/row['layout'])
            objects = list(layout['poses'].values())
            mean_x = sum(item['position_m'][0] for item in objects)/len(objects)
            dx = max(-.044,min(.044,-.31*mean_x))
            if human_technique:
                # Retrying an identical PhysX setup does not improve geometric
                # reach. Use different small, audited translations per retry.
                dy = (-.031,-.038,-.022,-.015,.019,-.046,.031,-.029,-.055)[variant%9]
                if variant%9 in (3,5,8):
                    dx = max(-.022,min(.022,-.18*mean_x))
            else:
                dy = (-.031,-.038,-.022)[variant%3]
            shared_shift = dx,dy
            if human_technique and variant%3==2:
                swept = {item['cube'] for item in data.get('technique',{}).get('swept',[])}
                remaining = [name for name in layout['poses'] if name.startswith('cube_') and name not in swept]
                retry = data.get('human_sweep_retries',[])
                if not data.get('pan_hold') and 'dustpan handle' in failure:
                    remaining = ['broom_shovel']
                elif data.get('pan_hold') and not data.get('technique',{}).get('acquired',{}).get('brush'):
                    remaining = ['broom']
                elif len(remaining)!=1 or not any(item['cube']==remaining[0] for item in retry):
                    remaining = []
                if remaining:
                    name = remaining[0]
                    x,y = layout['poses'][name]['position_m']
                    dx = max(-.052,min(.052,-.42*x))
                    dy = max(-.027,min(.027,-.32*(y+.095)))
                    profile += ['--layout-object',name]
            if human_technique and variant%4==2:
                poses = layout['poses']
                if any(word in failure for word in ('dustpan handle','grasp_pan','dustpan holding attempt')):
                    name = 'broom_shovel'
                elif 'no curobo brush grasp' in failure:
                    name = 'broom'
                elif (row['index'] in (6,12) and variant%8==6
                      and math.cos(data.get('grasp',{}).get('wrist_flip_rad',0.))<0.):
                    name = 'broom'
                    angle = 10 if variant%16==6 else -10
                    profile += ['--layout-broom-yaw-deg',str(angle)]
                else:
                    roles = read(ROOT/'layouts/clean_action_roles.json')[f"{row['index']:03d}"]
                    side = 1 if roles['brush_arm']==0 else -1
                    # Both cross-table reach and tabletop depth matter for
                    # the brush arm. The farthest x alone can pick the wrong block.
                    name = max((name for name in poses if name.startswith('cube_')),
                               key=lambda name: math.hypot(
                                   side*poses[name]['position_m'][0]+.30,
                                   poses[name]['position_m'][1]+.45))
                    x,y = poses[name]['position_m'][:2]
                    if side*x<.20 and math.hypot(side*x+.30,y+.45)<.72:
                        name = None
                if name:
                    x,y = poses[name]['position_m']
                    dy = -.026 if y>.04 else -.010
                    dx = math.copysign(.053,-x) if abs(x)>.10 else -.20*x
                    if name=='broom' and '--layout-broom-yaw-deg' in profile:
                        # Give the human-mapped brush arm room to take the
                        # handle with its forward wrist branch at pickup.
                        roles = read(ROOT/'layouts/clean_action_roles.json')[f"{row['index']:03d}"]
                        dx = -.032 if roles['brush_arm']==0 else .032
                        dy = -.039
                    elif name=='broom' and y>.06 and abs(x)<.12:
                        # This failure is on the pickup behind the work
                        # area, so use the permitted correction mostly in y.
                        dx,dy = -.15*x,-.051
                    elif name.startswith('cube_') and y>.10:
                        dx,dy = math.copysign(.046,-x),-.033
                    if name=='broom_shovel':
                        roles = read(ROOT/'layouts/clean_action_roles.json')[f"{row['index']:03d}"]
                        side = -1 if roles['pan_arm']==0 else 1
                        yaw = poses[name]['yaw_rad']
                        amplitude = 5 if variant%8==2 else 10
                        if (variant>=22 and x*side<-.10 and
                                any(word in failure for word in ('grasp_pan: tracking','dustpan holding attempt'))):
                            dx,dy = side*.070,-.020
                            amplitude = 5
                        change = min((-amplitude,amplitude),key=lambda degrees:
                                     side*math.cos(yaw+math.radians(degrees)))
                        profile += ['--layout-pan-yaw-deg',str(change)]
                    if '--layout-object' in profile:
                        profile[profile.index('--layout-object')+1] = name
                    else:
                        profile += ['--layout-object',name]
            if '--layout-object' in profile:
                object_index = profile.index('--layout-object')
                name = profile[object_index+1]
                if name.startswith('cube_'):
                    clear_shift = avoid_initial_pan_overlap(layout['poses'],name,dx,dy)
                    if clear_shift is None:
                        del profile[object_index:object_index+2]
                        dx,dy = shared_shift
                    else:
                        dx,dy = clear_shift
            profile += ['--layout-shift-m',f'{dx:.5f}',f'{dy:.5f}','--prior-unreachable',str(previous)]
    if human_technique:
        if variant%2:
            profile.append('--near-sweep-first')
        poses=(('-.029','73','80','67','55'),('-.046','67','80','55','90'),
               ('-.020','80','73','67','55'),('-.049','47','55','62','67','73'),
               ('-.036','62','73','78','54'),('-.055','55','65','77','85'),
               ('-.025','60','72','79','88'),('-.044','76','67','55','85'),
               ('-.061','45','57','72','83'))
        grip,*pitches=poses[variant%len(poses)]
        if row['index']==30 and variant in (38,46):
            grip,*pitches = (( '-.061','47','55','62','73') if variant==38
                             else ('-.036','62','55','47','73'))
        if prior_pan_lift_failed:
            pan_pitch_orders = (('68','55','80'),('55','68','80'),('72','62','82'))
            profile += ['--pan-grasp-pitches',*pan_pitch_orders[variant%len(pan_pitch_orders)]]
        return profile+['--grip-at-x',grip,'--grasp-pitches',*pitches]
    source = read(ROOT/row['layout'])['poses']
    x,y = source['broom_shovel']['position_m']
    yaw = source['broom_shovel']['yaw_rad']
    forward = math.cos(yaw),math.sin(yaw)
    cross = -forward[1],forward[0]
    pan_coordinates = []
    for name,value in source.items():
        if name.startswith('cube_'):
            xp,yp=value['position_m']
            delta = xp-x,yp-y
            pan_coordinates.append((sum(a*b for a,b in zip(delta,forward)),
                                    sum(a*b for a,b in zip(delta,cross))))
    aligned = all(along>.07 and abs(lateral)<.12 for along,lateral in pan_coordinates)
    if variant%3==0:
        profile += ['--grip-at-x','-.029','--grasp-pitches','73','80','67','55']
        if not aligned:
            profile += ['--stage-pan','--restage-pan']
    elif variant%3==1:
        profile += ['--stage-pan','--restage-pan','--grip-at-x','-.029','--grasp-pitches','64','80','73','55']
    else:
        profile += ['--grasp-pitches','67','80','90','55']
    return profile


def earlier_reach_failure(row):
    for path in sorted((REPORT/'attempts').glob(f"{row['index']:03d}_*/physics/result.json"),reverse=True):
        try:
            result=read(path)
        except (OSError,ValueError):
            continue
        if result.get('result_complete') and not result.get('success'):
            return path
    return None


def run_child(gpu, slot, row, output, log_path, *, replay=None, record=False, variant=0,
              previous=None, human_technique=False, restore=False, timeout=3600):
    entry='human_sweep_expert.py' if human_technique else 'collect_episode.py'
    argv = ['bash', str(ROOT/'tools/run_isolated.sh'), str(gpu), str(ROOT/'tools'/entry),
            '--gpu', str(gpu), '--layout-id', str(row['index']), '--output', str(output)]
    if record:
        argv.append('--record')
    if replay is not None:
        argv += ['--replay', str(replay)]
        if restore:
            argv.append('--restore-replay-state')
    else:
        argv += choose_physics(row,variant,previous,human_technique)
    rc = run_worker(argv,slot,log_path,(output,),timeout)
    report = output/'result.json'
    result = read(report) if report.is_file() else {}
    if rc != 0 or not result.get('success'):
        cause = result.get('error') or 'no completed result'
        cuda_failure = any(message in cause for message in (
            'CUDA error: an illegal memory access','device-side assert triggered','CUDA out of memory'))
        cuda_allocation = 'Failed to allocate' in cause and "device 'cuda:" in cause
        if cuda_failure or cuda_allocation:
            raise TransientWorkerError(f'worker CUDA context failed: {cause}; {log_path}')
        if not result.get('result_complete') and (
                rc in (-15,-9,0,137,143) or not log_path.stat().st_size):
            raise TransientWorkerError(f'worker exit {rc}: {cause}; {log_path}')
        raise RuntimeError(f'worker exit {rc}: {cause}; {log_path}')


def run_worker(argv,slot,log_path,output_dirs,timeout):
    env = {**os.environ, 'ICL022_WORKER_SLOT': str(slot)}
    with log_path.open('x') as log:
        child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        last_progress = started
        last_written = 0
        progress_paths = [log_path,*(directory/name for directory in output_dirs for name in (
            'result.json','control_250hz.jsonl','curobo_planner_calls.jsonl','video_frames.jsonl'))]
        while True:
            try:
                rc = child.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                stamps = []
                for path in progress_paths:
                    try:
                        stamps.append(path.stat().st_mtime_ns)
                    except FileNotFoundError:
                        continue
                observed = max(stamps,default=0)
                if observed>last_written:
                    last_written = observed
                    last_progress = time.monotonic()
                elapsed = time.monotonic()
                if elapsed-started<timeout and elapsed-last_progress<480:
                    continue
                rc = child.poll()
                if rc is not None:
                    break
                with suppress(ProcessLookupError):
                    os.killpg(child.pid,signal.SIGTERM)
                with suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=20)
                with suppress(ProcessLookupError):
                    os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                raise TransientWorkerError(f'worker timeout or stalled startup; {log_path}')
        if rc in (-15,-9,137,143):
            with suppress(ProcessLookupError):
                os.killpg(child.pid,signal.SIGKILL)
    return rc


def warm_worker_cache(gpu, slot):
    seeded = ROOT/'cache'/f'gpu{gpu}_slot{slot}'/'kit/cache'
    if seeded.exists():
        return
    candidate = Path(f'/data0/huangyulin/workspace/ICL030_classify_objects_bins/runtime/kit_gpu{gpu}/cache')
    if candidate.is_dir():
        seeded.mkdir(parents=True)
        subprocess.run(['cp', '-a', '--reflink=auto', str(candidate)+'/.' , str(seeded)], check=True)


def remove_rejected_media(directory):
    # Keep the controls, layouts, final-state evidence and logs for diagnosis.
    for filename in ('depth.parquet','video.mp4','video_left_wrist.mp4','video_right_wrist.mp4',
                     'video_left_front.mp4','video_right_front.mp4'):
        (directory/filename).unlink(missing_ok=True)


def verified_physics(row):
    label = f"{row['index']:03d}"
    archived = ROOT/'reports/motion_quality/before_fix'/f'episode_{label}'/'result.json'
    rejected_replay = read(archived).get('replay') if archived.is_file() else None
    rejected_path = Path(rejected_replay).resolve() if rejected_replay else None
    review_file = ROOT/'reports/motion_quality/rejected_staging.json'
    review = read(review_file).get(row['source_id'],[]) if review_file.is_file() else []
    attempts = (REPORT/'human_attempts').glob(f"{label}_*/physics/result.json")
    for path in sorted(attempts,key=lambda candidate:candidate.stat().st_mtime,reverse=True):
        if rejected_path is not None and path.parent.resolve()==rejected_path:
            continue
        result = read(path)
        if review and result.get('reviewed_pan_placements')!=review:
            continue
        technique = result.get('technique',{})
        if (result.get('success') and result.get('strict_success') and result.get('result_complete')
                and result.get('seed')==row['seed'] and result.get('source_id')==row['source_id']
                and result.get('sweep_motion_protocol')==MOTION_PROTOCOL
                and technique.get('profile')=='human_bimanual_sweep_v1'
                and technique.get('passed') and technique.get('motion_profile')=='fast_transit_v1'
                and planned_front_contact(result)):
            return path.parent
    return None


def existing_acceptance(directory, row):
    evidence = read(directory/'acceptance.json')
    if (
        not evidence.get('video_decoded')
        or evidence.get('initial_frames',{}).get('protocol') != START_PROTOCOL
        or (evidence.get('capture_mode')=='live' and not evidence.get('live_replay_verification'))
        or evidence.get('source_id')!=row['source_id'] or evidence.get('seed')!=row['seed']
        or evidence.get('result_sha256')!=sha(directory/'result.json')
        or evidence.get('layout_sha256')!=sha(directory/'layout.json')
        or row['layout_sha256']!=sha(directory/'source_layout.json')
    ):
        raise RuntimeError(f'Resume evidence mismatch: {directory}')
    evidence_result = read(directory/'result.json')
    physics = read(Path(evidence_result['replay'])/'result.json') if evidence_result.get('replay') else evidence_result
    if not planned_front_contact(physics):
        raise RuntimeError(f'Accepted episode used the brush side: {directory}')
    for filename in (*CAMERAS,'depth.parquet','joint.parquet','ee_pose.parquet',
                     'ee_delta.parquet','control_250hz.jsonl'):
        if (directory/filename).stat().st_size<=0:
            raise RuntimeError(f'Missing accepted data: {directory/filename}')
    return evidence


def promote_capture(capture,row,physics,gpu,slot,accepted):
    accepted.update(exit_code=0,gpu=gpu,slot=slot,
                    physics_result=str((physics/'result.json').relative_to(ROOT)))
    write(capture/'acceptance.json',accepted)
    destination = DATA/f"episode_{row['index']:03d}"
    with LOCK:
        if destination.exists():
            return existing_acceptance(destination,row)
        capture.rename(destination)
    return accepted


def verify_live_capture(gpu,slot,row,capture,attempt,stop,min_gpu_mib,host_gib):
    physics = attempt/'live_physics'
    physics.mkdir()
    for filename in ('result.json','layout.json','source_layout.json','control_250hz.jsonl'):
        shutil.copy2(capture/filename,physics/filename)
    admit(gpu,slot,stop,min_gpu_mib,host_gib)
    replay = attempt/'live_replay_verified'
    run_child(gpu,slot,row,replay,attempt/'live_replay_verified.log',
              replay=physics,human_technique=True,restore=True)
    write(capture/'live_replay_verification.json',dict(
        result=str((replay/'result.json').relative_to(ROOT)),
        result_sha256=sha(replay/'result.json'),
        controls_sha256=sha(physics/'control_250hz.jsonl')))
    return physics


def execute_bundle(gpu,slot,work,stop,min_gpu_mib,host_gib):
    plans, ready, outcomes = [], [], {}
    for row,variant in work:
        idx = row['index']
        destination = DATA/f'episode_{idx:03d}'
        if destination.exists():
            outcomes[idx] = existing_acceptance(destination,row)
            continue
        if verified_physics(row) is not None:
            ready.append((row,variant))
            continue
        attempt = REPORT/'human_attempts'/f'{idx:03d}_{time.time_ns()}_gpu{gpu}_s{slot}_bundle'
        attempt.mkdir(parents=True)
        physics = attempt/'physics'
        request = dict(layout_id=idx,physics_output=str(physics),
                       physics_options=choose_physics(row,variant,earlier_human_failure(row),True))
        plans.append((row,variant,physics,request))
    if plans:
        admit(gpu,slot,stop,min_gpu_mib,host_gib)
        warm_worker_cache(gpu,slot)
        manifest = plans[0][2].parent/'bundle.json'
        write(manifest,[request for _,_,_,request in plans])
        log = manifest.with_name('bundle.log')
        argv = ['bash',str(ROOT/'tools/run_isolated.sh'),str(gpu),str(ROOT/'tools/collect_pair.py'),
                '--gpu',str(gpu),'--manifest',str(manifest)]
        outputs = tuple(physics for _,_,physics,_ in plans)
        try:
            exit_code = run_worker(argv,slot,log,outputs,5400)
        except RuntimeError as exc:
            exit_code = str(exc)
        for row,variant,physics,_ in plans:
            if verified_physics(row) is not None:
                ready.append((row,variant))
                continue
            result = physics/'result.json'
            report = read(result) if result.is_file() else {}
            error = report.get('error')
            error_type = RuntimeError
            if not report.get('result_complete') and (
                    exit_code in (-15,-9,0,137,143) or 'stalled startup' in str(exit_code)
                    or not log.stat().st_size):
                error_type = TransientWorkerError
            outcomes[row['index']] = error_type(
                f'Physics bundle worker exit {exit_code}: {error or "trial incomplete"}; {log}')
    for row,variant in ready:
        try:
            outcomes[row['index']] = execute(gpu,slot,row,stop,min_gpu_mib,host_gib,variant)
        except (OSError,RuntimeError) as exc:
            outcomes[row['index']] = exc
    return outcomes


def execute(gpu,slot,row,stop,min_gpu_mib,host_gib,variant):
    locks = REPORT/'layout_locks'
    locks.mkdir(exist_ok=True)
    with (locks/f"{row['index']:03d}.lock").open('a') as lock:
        while not stop.is_set():
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                stop.wait(15)
            else:
                return execute_locked(gpu,slot,row,stop,min_gpu_mib,host_gib,variant)
    raise InterruptedError('operator requested stop')


def layout_is_available(index):
    path = REPORT/'layout_locks'/f'{index:03d}.lock'
    try:
        with path.open('rb') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return False
    except FileNotFoundError:
        pass
    return True


def slot_is_reserved(gpu,slot):
    path = ROOT/'cache'/f'gpu{gpu}_slot{slot}'/'target_admission.lock'
    try:
        with path.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def execute_locked(gpu,slot,row,stop,min_gpu_mib,host_gib,variant):
    destination=DATA/f"episode_{row['index']:03d}"
    if destination.exists():
        return existing_acceptance(destination,row)
    tag=f"{row['index']:03d}_{time.time_ns()}_gpu{gpu}_s{slot}"
    attempt=REPORT/'human_attempts'/tag
    attempt.mkdir(parents=True)
    prior=earlier_human_failure(row)
    existing = verified_physics(row)
    physics = existing or attempt/'physics'
    warm_worker_cache(gpu,slot)
    if existing is None:
        admit(gpu,slot,stop,min_gpu_mib,host_gib)
        run_child(gpu,slot,row,physics,attempt/'physics.log',variant=variant,
                  previous=prior,human_technique=True,timeout=1200)
    restore_initial = read(physics/'result.json').get('scene_reset',{}).get('mode')=='pose_only'
    capture = attempt/'capture'
    # Independent replays do not instantiate cuRobo or allocate its search
    # buffers. Keep the larger secondary-slot reserve for live planning.
    replay_gpu_mib = min(min_gpu_mib,22500)
    final_capture = sum(1 for _ in DATA.glob('episode_*/acceptance.json'))==74
    admit(gpu,slot,stop,replay_gpu_mib,host_gib,last_episode_work=final_capture)
    try:
        try:
            run_child(gpu,slot,row,capture,attempt/'capture.log',replay=physics,record=True,
                      human_technique=True,restore=restore_initial)
        except RuntimeError:
            remove_rejected_media(capture)
            capture = attempt/'capture_replay_retry'
            admit(gpu,slot,stop,replay_gpu_mib,host_gib,last_episode_work=final_capture)
            run_child(gpu,slot,row,capture,attempt/'capture_replay_retry.log',replay=physics,
                      record=True,human_technique=True,restore=not restore_initial)
        accepted = check(capture,row)
    except (ValueError,OSError,RuntimeError):
        remove_rejected_media(capture)
        capture = attempt/'capture_live'
        admit(gpu,slot,stop,min_gpu_mib,host_gib)
        try:
            run_child(gpu,slot,row,capture,attempt/'capture_live.log',record=True,variant=variant,
                      previous=prior,human_technique=True)
            physics = verify_live_capture(gpu,slot,row,capture,attempt,stop,min_gpu_mib,host_gib)
            accepted = check(capture,row)
        except (ValueError,OSError,RuntimeError):
            remove_rejected_media(capture)
            raise
    return promote_capture(capture,row,physics,gpu,slot,accepted)


def earlier_human_failure(row):
    label = f"{row['index']:03d}"
    attempts = (REPORT/'human_attempts').glob(f"{label}_*/physics/result.json")
    pilots = (ROOT/'reports/human_technique').glob(f"*_{label}/result.json")
    for source in sorted([*attempts,*pilots],key=lambda path:path.stat().st_mtime,reverse=True):
        data=read(source)
        failure = str(data.get('error','')).lower()
        if (data.get('result_complete') and not data.get('success') and
                any(word in failure for word in ('unreachable','curobo','staging position','sweep route',
                                                'grasp_pan: tracking','dustpan holding attempt',
                                                'no plan remains in the measured bristle band'))):
            return source
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--slots-per-gpu', type=int, default=1)
    parser.add_argument('--extra-gpus',type=int,nargs='+',default=[])
    parser.add_argument('--warm-pairs',action='store_true',help='reuse the scene for physics planning only')
    parser.add_argument('--bundle-size',type=int,default=1)
    parser.add_argument('--min-free-mib', type=int, default=18500)
    parser.add_argument('--host-available-gib', type=int, default=40)
    parser.add_argument('--passes', type=int, default=3,help='use zero to keep retrying incomplete layouts')
    parser.add_argument('--variant-offset', type=int, default=0,
                        help='resume with the next set of planning parameters')
    args = parser.parse_args()
    if not 1 <= len(set(args.gpus)) == len(args.gpus) <= 4 or not 1 <= args.slots_per_gpu <= 2:
        parser.error('use one to four distinct physical GPUs and one or two slots per GPU')
    if set(args.extra_gpus)-set(args.gpus) or len(set(args.extra_gpus))!=len(args.extra_gpus):
        parser.error('extra workers must use distinct GPUs already in the main GPU list')
    if min(args.passes,args.variant_offset)<0 or not 1<=args.bundle_size<=4:
        parser.error('passes and variant offset must be nonnegative, bundle size between 1 and 4')
    if args.bundle_size>1 and not args.warm_pairs:
        parser.error('multiple layouts per worker require --warm-pairs')
    REPORT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    with (REPORT/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(f'{now()} starting clean supervisor on {args.gpus}',flush=True)
        dispatch(args)


def dispatch(args):
    pool_slots = [(gpu,slot) for gpu in args.gpus
                  for slot in range(max(args.slots_per_gpu,1+int(gpu in args.extra_gpus)))]
    entries = read(ROOT/'layouts/source_index.json')['episodes']
    if sorted(row['index'] for row in entries) != list(range(75)) or len({row['source_id'] for row in entries}) != 75:
        raise RuntimeError('fixed source manifest must describe 75 distinct episodes')
    already = {}
    for row in entries:
        episode = DATA/f"episode_{row['index']:03d}"
        if (episode/'acceptance.json').is_file():
            already[row['index']] = existing_acceptance(episode,row)
    fingerprint = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for group in ('tools','assets','layouts/official')
                   for p in sorted((ROOT/group).rglob('*')) if p.is_file() and not p.name.startswith('.')}
    snapshot = REPORT/'build_sha256.json'
    if snapshot.is_file():
        shutil.copy2(snapshot,REPORT/f'build_sha256_before_{time.time_ns()}.json')
    write(snapshot, fingerprint)
    completed = dict(already)
    last_status=REPORT/'status.json'
    failures = {int(idx): messages for idx,messages in read(last_status).get('failed',{}).items()} if last_status.is_file() else {}
    recollection_review = ROOT/'reports/motion_quality/recollection.json'
    reviewed = read(recollection_review) if recollection_review.is_file() else []
    recollection = {row['layout_id']:index for index,row in enumerate(reviewed)}
    stop = threading.Event()
    running = {}

    def save_progress(status):
        for row in entries:
            idx = row['index']
            evidence = DATA/f'episode_{idx:03d}'/'acceptance.json'
            try:
                accepted = read(evidence)
            except FileNotFoundError:
                completed.pop(idx,None)
                continue
            if (accepted['source_id']==row['source_id'] and accepted.get('video_decoded')
                    and accepted.get('initial_frames',{}).get('protocol')==START_PROTOCOL
                    and (accepted.get('capture_mode')!='live' or accepted.get('live_replay_verification'))):
                completed[idx] = accepted
            else:
                completed.pop(idx,None)
        write(DATA/'index.json',[completed[idx] for idx in sorted(completed)])
        write(REPORT/'status.json', dict(status=status, updated_at=now(), supervisor_pid=os.getpid(),
              completed=len(completed), expected=75, on_gpu=list(running.values()), successes=completed,
              failed=failures, missing=[r['index'] for r in entries if r['index'] not in completed]))

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    save_progress('running')
    with ThreadPoolExecutor(max_workers=len(pool_slots)) as pool:
        passes = range(args.passes) if args.passes else count()
        for attempt in passes:
            priorities = {3:0,8:1,40:2,41:3,47:4,39:5,69:6,4:7,17:8,35:9}
            corrections = {3,8,39,40,41,47,69}
            almost = {3,4,17,22,51}
            remaining_rows = [row for row in entries if row['index'] not in completed
                              and not (DATA/f"episode_{row['index']:03d}"/
                                       'pending_replay_acceptance.json').is_file()]
            if not remaining_rows and len(completed)<len(entries):
                stop.wait(20)
                save_progress('running')
                if stop.is_set():
                    break
                continue
            attempted = {int(p.name.split('_',1)[0])
                         for p in (REPORT/'human_attempts').glob('[0-9][0-9][0-9]_*')}
            physics_ready = {row['index'] for row in remaining_rows if verified_physics(row)}
            def priority(row):
                idx = row['index']
                if idx in recollection:
                    return 0,recollection[idx]
                stage = 0 if idx in physics_ready else 1 if idx in corrections or idx not in attempted else 2
                return stage+1,priorities.get(idx,10+idx)
            remaining = deque(sorted(remaining_rows,key=priority))
            pending = {}
            transient_retries = Counter()

            def schedule(spec):
                rows = []
                limit = 1 if remaining[0]['index'] in recollection else args.bundle_size
                for _ in range(len(remaining)):
                    if len(rows)>=limit:
                        break
                    row = remaining.popleft()
                    if row['index'] in completed:
                        continue
                    if layout_is_available(row['index']):
                        rows.append(row)
                    else:
                        remaining.append(row)
                if not rows:
                    return False
                gpu, slot = spec
                memory = max(args.min_free_mib,30000) if slot else args.min_free_mib
                ram = max(args.host_available_gib,55) if slot else args.host_available_gib
                work = []
                for row in rows:
                    idx = row['index']
                    failure_count = len(failures.get(idx,[]))
                    variant = args.variant_offset+attempt+bool(failure_count)
                    if idx in almost and failure_count:
                        variant = args.variant_offset+attempt+(1 if failure_count>1 else 2)
                    work.append((row,variant))
                if args.bundle_size==1:
                    row,variant = work[0]
                    future = pool.submit(execute,gpu,slot,row,stop,memory,ram,variant)
                else:
                    future = pool.submit(execute_bundle,gpu,slot,work,stop,memory,ram)
                running[spec] = dict(gpu=gpu,slot=slot,episode=rows[0]['index'],attempt=attempt+1,
                                     batch=[dict(episode=row['index'],variant=variant)
                                            for row,variant in work])
                pending[future] = (rows,spec)
                return True

            while pending or (remaining and not stop.is_set() and len(completed)<len(entries)):
                if remaining and not stop.is_set():
                    try:
                        free = gpu_memory()
                        ram = host_memory()
                    except subprocess.SubprocessError:
                        free,ram = {},0.
                    for spec in pool_slots:
                        gpu,slot = spec
                        memory = max(args.min_free_mib,30000) if slot else args.min_free_mib
                        minimum_ram = max(args.host_available_gib,55) if slot else args.host_available_gib
                        if (remaining and spec not in running and ram>=minimum_ram
                                and free.get(gpu,0)>=memory and not existing_task_worker(gpu,slot)
                                and not slot_is_reserved(gpu,slot)
                                and schedule(spec)):
                            ram -= 6
                if pending:
                    finished,_ = wait(tuple(pending),timeout=20,return_when=FIRST_COMPLETED)
                else:
                    if remaining and not stop.is_set():
                        stop.wait(20)
                    finished = ()
                for future in finished:
                    rows, spec = pending.pop(future)
                    running.pop(spec)
                    try:
                        value = future.result()
                    except Exception as exc:
                        value = {row['index']:exc for row in rows}
                    if args.bundle_size==1 and 'index' in value:
                        value = {rows[0]['index']:value}
                    for idx,evidence in value.items():
                        if isinstance(evidence,Exception):
                            failures.setdefault(idx, []).append(str(evidence))
                            print(f"{now()} ep {idx:03d} failed on {spec}: {evidence}", flush=True)
                            if (isinstance(evidence,TransientWorkerError)
                                    and transient_retries[idx]==0 and idx not in completed):
                                transient_retries[idx] += 1
                                remaining.appendleft(next(row for row in rows if row['index']==idx))
                        else:
                            completed[idx] = evidence
                            print(f"{now()} accepted {idx:03d} ({len(completed)}/75)", flush=True)
                save_progress('running')
            if len(completed) == 75 or stop.is_set():
                break
    save_progress('complete' if len(completed) == 75 else 'needs_attention')


if __name__ == '__main__':
    main()
