"""Check a recorded clean episode against its real source and synchronized files."""
import argparse
import hashlib
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess

from video_writer import load_pyav
from audit_sweep_motion import audit as audit_sweep_motion
from initial_frame_audit import check_initial_frames
from layout_adjustment import apply_layout_adjustment, apply_object_translations, translation_limit

CAMERAS = (
    'video.mp4', 'video_left_wrist.mp4', 'video_right_wrist.mp4',
    'video_left_front.mp4', 'video_right_front.mp4',
)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def planned_front_contact(result):
    angles = [attempt['offset'] for stroke in result.get('stroke_preflight',[])
              for attempt in stroke['variants'] if attempt.get('passed')]
    return bool(angles) and max(abs(angle) for angle in angles)<=32


def check_technique(result, source):
    root = Path(__file__).resolve().parents[2]
    expected_roles = load(root/('layouts/hard/action_roles.json' if result.get('suite')=='hard' else 'layouts/clean_action_roles.json'))[f"{source['index']:03d}"]
    evidence = result.get('technique', {})
    roles = evidence.get('source_roles', {})
    acquired = evidence.get('acquired', {})
    released = evidence.get('released', {})
    if (evidence.get('profile') != 'human_bimanual_sweep_final' or not evidence.get('passed')
            or evidence.get('motion_profile') != 'fast_transit_final'
            or roles != expected_roles
            or roles.get('source_id') != source['source_id']
            or roles.get('source_review') != 'visual_setup_and_contact_frames'
            or {roles.get('brush_arm'),roles.get('pan_arm')} != {0,1}
            or set(acquired) != {'brush','pan'} or set(released) != {'brush','pan'}
            or min(released.values()) <= max(acquired.values())
            or evidence.get('brushed_while_holding_pan',0) < 1 or evidence.get('gripper_loss_samples') != 0
            or not result.get('pan_follow') or result.get('brush_transfers')):
        raise ValueError('Missing continuous source-matched bimanual technique evidence')
    actions = [item for item in result.get('events', []) if item.get('phase','').startswith('contact:')]
    if not actions or any(
        item['arm']!=roles['brush_arm'] or not max(acquired.values())<=item['step']<min(released.values())
        for item in actions
    ):
        raise ValueError('A sweep contact used the wrong hand or happened outside the dual grip interval')
    placements = result['pan_follow']
    physics = load(Path(result['replay'])/'result.json') if result.get('replay') else result
    if not planned_front_contact(physics):
        raise ValueError('Sweep included a sideways brush approach')
    frontal = evidence.get('front_brush')
    if frontal and (frontal.get('profile')!='leading_bristle_face' or
            sum(frontal.get('samples',{}).values())<2):
        raise ValueError('Missing measured movement in front of the bristle face')
    if frontal and max(frontal.get('side_samples',{}).values(),default=0)>=8:
        raise ValueError('Brush-side contact moved a block laterally')
    if any(action['arm']!=roles['pan_arm'] or not max(acquired.values())<=action['step']<min(released.values())
           for action in placements):
        raise ValueError('Dustpan repositioning did not use the source pan arm during the dual grip interval')
    timing = result.get('executed_timing',[])
    return dict(profile=evidence['profile'],motion_profile=evidence['motion_profile'],
                simulation_duration_s=result['steps']*result['physics_dt_s'],
                return_duration_s={str(action['arm']):action['steps']*result['physics_dt_s']
                                   for action in timing if action['phase']=='return_to_origin'},
                brush_arm=roles['brush_arm'],pan_arm=roles['pan_arm'],
                dual_contact_samples=evidence['brushed_while_holding_pan'],
                front_face_samples=frontal.get('samples') if frontal else None,
                pan_repositions=len(placements),gripper_loss_samples=evidence['gripper_loss_samples'])


def video_shape_and_frames(path, full_decode, av):
    if av is not None:
        with av.open(str(path),mode='r') as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            width,height = stream.width,stream.height
            rate = stream.base_rate or stream.average_rate
            count = stream.frames
            if full_decode:
                count = 0
                for frame in container.decode(stream):
                    if frame.is_corrupt or (frame.width,frame.height)!=(width,height):
                        raise ValueError(f'Invalid decoded video frame in {path}')
                    count += 1
            return width,height,str(rate),count
    args = ['ffprobe','-v','error','-threads','1','-select_streams','v:0','-show_entries',
            'stream=width,height,r_frame_rate,nb_frames,nb_read_frames','-of','json',str(path)]
    if full_decode:
        args.insert(3,'-count_frames')
    for retry in range(3):
        try:
            output = subprocess.check_output(args,text=True,timeout=240)
            break
        except subprocess.CalledProcessError as exc:
            if exc.returncode>=0 or retry==2:
                raise
    info = json.loads(output)['streams'][0]
    count = int(info['nb_read_frames' if full_decode else 'nb_frames'])
    return info['width'],info['height'],str(Fraction(info['r_frame_rate'])),count


def check_initial_layout(result, layout):
    root = Path(__file__).resolve().parents[2]
    source = root/('layouts/hard/official' if result.get('suite')=='hard' else 'layouts/official')/f"{result['layout_id']:03}.json"
    expected = load(source)
    adjustment = result.get('layout_adjustment')
    if adjustment:
        translation = adjustment['translation_m']
        target = adjustment.get('object')
        individual = adjustment.get('object_translations_m')
        pan_yaw = adjustment.get('pan_yaw_deg',0.)
        broom_yaw = adjustment.get('broom_yaw_deg',0.)
        if (len(translation)!=3 or translation[2]!=0.
                or math.hypot(*translation)>translation_limit(target)+.000001
                or not math.isfinite(math.hypot(*translation))
                or not math.isfinite(pan_yaw) or not math.isfinite(broom_yaw)
                or (pan_yaw and ((target!='broom_shovel' and 'broom_shovel' not in (individual or {}))
                                or abs(pan_yaw)>12.))
                or (broom_yaw and (target!='broom' or abs(broom_yaw)>10.))
                or adjustment['original_sha256']!=sha(source)):
            raise ValueError('Source layout correction exceeds the recorded reachability bounds')
        if individual:
            if target is not None or any(translation) or broom_yaw:
                raise ValueError('Cannot combine per-object corrections with another layout adjustment')
            apply_object_translations(expected,individual)
            if pan_yaw:
                apply_layout_adjustment(expected,(0.,0.),'broom_shovel',pan_yaw)
        else:
            apply_layout_adjustment(expected,translation,target,pan_yaw or broom_yaw)
    if layout!=expected:
        raise ValueError('Initial calibrated layout differs from its recorded source correction')
    configured = {item['label']:item for items in layout['Rigid'].values() for item in items}
    measured = result['initial_state']['objects']
    if measured.keys() != configured.keys():
        raise ValueError('Initial simulation objects differ from the source layout')
    for name, target in configured.items():
        actual = measured[name]
        q_actual = actual['quaternion_wxyz']
        q_target = target['default_ori']
        norm = math.hypot(*q_actual)*math.hypot(*q_target)
        alignment = abs(math.fsum(a*b for a,b in zip(q_actual,q_target)))/norm if norm else 0.
        distance = math.dist(actual['position'],target['default_pos'])
        if not (distance <= .002 and alignment >= math.cos(math.radians(.5))):
            raise ValueError(f'Initial PhysX pose does not match the source layout for {name}')


def check_live_replay(directory, row):
    root = Path(__file__).resolve().parents[2]
    evidence = load(directory/'live_replay_verification.json')
    result_path = (root/evidence['result']).resolve()
    result_path.relative_to(root)
    verified = load(result_path)
    if (evidence['result_sha256'] != sha(result_path)
            or evidence['controls_sha256'] != sha(directory/'control_250hz.jsonl')
            or not all(verified.get(field) for field in ('success','result_complete','strict_success',
                                                        'arm_at_origin','pan_upright'))
            or verified.get('robodojo_reward') != [1.0]
            or not verified.get('replay') or verified.get('record')
            or any(verified[key] != row[key] for key in ('source_id','seed','layout_sha256'))):
        raise ValueError('Live collection is missing a successful independent physical replay')
    return evidence


def check(directory, source, full_decode=True, *, require_human_technique=True):
    row = load(directory/'result.json')
    original = load(directory/'source_layout.json')
    fields = ('success', 'result_complete', 'strict_success', 'arm_at_origin', 'pan_upright', 'record')
    if not all(row.get(field) is True for field in fields) or row.get('robodojo_reward') != [1.0]:
        raise ValueError('Collected episode did not pass physical and goal validation')
    if not (row['source_id'] == original['source_id'] == source['source_id']
            and row['layout_id'] == original['index'] == source['index']
            and row['seed'] == source['seed']
            and row['layout_sha256'] == sha(directory/'layout.json')
            and source['layout_sha256'] == sha(directory/'source_layout.json')):
        raise ValueError('Source identity or replay layout hash does not match the fixed source manifest')
    layout = load(directory/'layout.json')
    check_initial_layout(row,layout)
    technique = check_technique(row,source) if require_human_technique else None
    if len(row.get('brush_contact', {})) != 3 or any(
        r['samples'] < 2 or r['travel_near_brush_m'] <= .006 for r in row['brush_contact'].values()
    ):
        raise ValueError('Brush interaction evidence is missing')
    live_replay = None
    if row.get('replay'):
        physics = load(Path(row['replay'])/'result.json')
        if (row['source_id'] != physics['source_id'] or row['layout_sha256'] != physics['layout_sha256']
                or row.get('asset_profile') != physics.get('asset_profile')):
            raise ValueError('Replay source and capture must use the same person, layout and assets')
        check_initial_layout(physics,layout)
        initial = max(math.dist(item['position'], physics['initial_state']['objects'][name]['position'])
                      for name,item in row['initial_state']['objects'].items())
        final = max(math.dist(item['position'], physics['final_state']['objects'][name]['position'])
                    for name,item in row['final_state']['objects'].items())
        if initial > .002:
            raise ValueError(f'Independent replay initial pose differs from physics by {initial}m')
    else:
        initial = final = None
        live_replay = check_live_replay(directory,row)
    controls = directory/'control_250hz.jsonl'
    with controls.open() as stream:
        count = 0
        for count,line in enumerate(stream,1):
            tick = json.loads(line)
            if tick['step'] != count or len(tick['joints']) != 2 or len(tick['control']) != 4:
                raise ValueError(f'Incomplete dual-arm replay controls at step {count}')
    if count != row['steps']:
        raise ValueError(f'Replay control count {count} differs from physics count {row["steps"]}')
    frame_count = row['video_frames']
    validation = row['dataset_validation']
    if frame_count < 30 or validation != dict(video_frames_per_camera=frame_count,
            trajectory_rows=frame_count, depth_rows=5*frame_count):
        raise ValueError('Expected five synchronized RGB-D streams and trajectory rows')
    if set(row['camera_videos']) != {'cam_head', 'cam_left_wrist', 'cam_right_wrist',
                                     'cam_left_front', 'cam_right_front'}:
        raise ValueError('Camera names differ from the shared five-camera contract')
    av = load_pyav(Path(__file__).resolve().parents[2])
    first_frames = check_initial_frames(directory,row,CAMERAS,av)
    motion_quality = audit_sweep_motion(directory) if require_human_technique else None
    if motion_quality and motion_quality['requires_recollection']:
        raise ValueError('Capture contains an ineffective sweep or an uncommitted dustpan move')
    for filename in CAMERAS:
        shape = video_shape_and_frames(directory/filename,full_decode,av)
        if shape != (640,480,'30',frame_count):
            raise ValueError(f'{filename}: video stream differs from capture timeline: {shape}')
    return dict(index=row['layout_id'], source_id=row['source_id'], seed=row['seed'],
                frames=frame_count, depth_rows=5*frame_count, layout_sha256=row['layout_sha256'],
                source_layout_sha256=source['layout_sha256'], result_sha256=sha(directory/'result.json'),
                video_decoded=full_decode, technique=technique, capture_mode='independent_replay' if row.get('replay') else 'live',
                initial_frames=first_frames,
                sweep_motion_quality=motion_quality,
                live_replay_verification=live_replay,
                replay_max_initial_difference_m=initial,
                replay_max_final_difference_m=final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--headers-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    index = load(root/'layouts/source_index.json')['episodes']
    row = load(args.episode/'result.json')
    source = next(item for item in index if item['index'] == row['layout_id'])
    print(json.dumps(check(args.episode, source, not args.headers_only), indent=2))


if __name__ == '__main__':
    main()
