"""Human-aligned ICL022 expert with fixed brush and dustpan roles."""
from collections import defaultdict
from copy import deepcopy
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import collect_episode as native
from audit_sweep_motion import BRISTLE_BASE, MOTION_PROTOCOL
from audit_arm_motion import recorded_clearance_joints, tcp_detour, winding
from build_scene import CUBE_HALF, TABLE_Z
from mobile_pan_expert import MobilePanEpisode
from human_collision import HumanSweepBackend
from shared_runtime.curobo_planning import quaternion


PAN_PAYLOAD_BOUNDS = np.asarray([
    # Collision part bounds in the beveled dustpan USD's local coordinates.
    [[-.0645,-.0665,0.],[.0305,.0665,.004]],
    [[-.067,-.0665,0.],[-.063,.0665,.028]],
    [[-.0655,-.068,0.],[.0355,-.064,.024]],
    [[-.0655,.064,0.],[.0355,.068,.024]],
    [[-.121,-.009,0.],[-.065,.009,.016]],
    [[.023,-.064,0.],[.060,.064,.004]],
])
class HumanSweepEpisode(MobilePanEpisode):
    return_joint_speed = 2.55
    return_minimum_duration = .40
    return_settle_steps = 24
    brush_pitch_candidates = (0.,-9.,9.)
    brush_yaw_offsets = (0,10,-10,18,-18,26,-26,32,-32)
    contact_waypoint_spacing = .040
    seat_bristles_before_contact = True
    continuous_contact_motion = True
    screen_all_pan_candidates = True
    screen_brush_approach = False
    maximum_brush_withdraw_height = .043
    backend_class = HumanSweepBackend

    def motion_timing(self, phase, speed):
        if (self.args.compact_motion and not self.args.hard and self.args.layout_id==30
                and self.carried_cubes and phase in ('raise_pan_above_blocks','reposition_pan','place_near_block')):
            return speed*1.12, 1.45, .8, .24, 24
        if phase in self.hard_transit_tracking_phases:
            if phase=='place_near_block':
                return speed*1.10, 1.9, .58, .26, 26
            return speed*1.43, 2.32, .47, .22, 24
        if phase in ('clear_brush_for_pan','steady_pan_approach','approach_stroke','withdraw_brush',
                     'retreat_after_release','retreat_steady_pan','reposition_pan','raise_pan_above_blocks'):
            return speed*1.65, 2.75, .40, .20, 20
        if phase in ('return_broom_to_table','place_near_block','lower_brush'):
            return speed*1.20, 2.1, .53, .24, 24
        if phase.startswith('contact:'):
            return speed*1.14, 1.95, .57, .25, 26
        return super().motion_timing(phase,speed)

    def brush_placement_yaws(self, pickup_yaw, current_yaw):
        rotation = abs(np.angle(np.exp(1j*(pickup_yaw-current_yaw))))
        if rotation > np.deg2rad(40.):
            return current_yaw,pickup_yaw
        return tuple(dict.fromkeys((pickup_yaw,current_yaw)))

    def pan_lift_targets(self, holder, pan_rotation):
        vertical = super().pan_lift_targets(holder,pan_rotation)
        position,_ = self.pose('broom_shovel')
        toward_base = holder.kine.base[:3,3]-position
        toward_base[2] = 0.
        toward_base /= max(np.linalg.norm(toward_base),.001)
        toward_holder = .042*native.UP+.025*toward_base
        identity = np.eye(3)
        # A shallow tilt around the tray centre gives a nearly extended
        # holder another way to lift without dragging the tray.
        tilted = tuple((toward_holder,Rotation.from_rotvec(axis*angle).as_matrix())
                       for axis in (pan_rotation[:,0],pan_rotation[:,1])
                       for angle in (.10,-.10))
        cargo_clearance = ()
        loose = [self.pose(name)[0] for name in native.CUBES if name not in self.carried_cubes]
        if self.carried_cubes and loose:
            nearest = min(loose,key=lambda point:np.linalg.norm(position[:2]-point[:2]))
            away = position-nearest
            away[2] = 0.
            away /= max(np.linalg.norm(away),.001)
            cargo_clearance = ((.054*native.UP+.032*away,identity),
                               (.070*native.UP+.048*away,identity))
        return (*vertical,(.026*native.UP,identity),(toward_holder,identity),
                (.043*native.UP-.023*pan_rotation[:,0],identity),
                (toward_holder,native.rot(.15)),(toward_holder,native.rot(-.15)),
                *cargo_clearance,*tilted)

    def check_pan_grasp_departure(self, arm, joints, wrist, wrist_rotation, pan, pan_rotation):
        if self.args.hard or self.args.layout_id!=30:
            return
        # In this layout a grasp can reach the handle with the wrist already
        # too extended to lift. Screen the departure before closing fingers.
        for displacement,rotation in self.pan_lift_targets(arm,pan_rotation):
            if displacement[2]<.035:
                continue
            target = pan+displacement+rotation@(wrist-pan)
            try:
                self.curobo_backend.plan_pose(arm.index,joints,target,rotation@wrist_rotation,
                                              'preflight_pan_grasp_lift','broom_shovel')
            except RuntimeError:
                continue
            return
        raise native.SweepUnreachable('Extended dustpan grasp has no cuRobo lift')

    def check_motion_path(self, arm, phase, path):
        if self.args.compact_motion and winding(path):
            raise native.SweepUnreachable(f'{phase}: planned arm motion contains joint winding')
        if self.args.compact_motion and not phase.startswith('contact:'):
            samples = np.unique(np.linspace(0,len(path)-1,min(65,len(path)),dtype=int))
            transforms = np.asarray([arm.kine.fk(path[index]) for index in samples])
            if tcp_detour(transforms[:,:3,3],Rotation.from_matrix(transforms[:,:3,:3])):
                raise native.SweepUnreachable(f'{phase}: planned wrist motion contains a long detour')
        contact_motion = phase.startswith('contact:')
        if self.held=='broom' and (contact_motion or phase=='approach_stroke'):
            wrist = np.eye(4)
            wrist[:3,3],wrist[:3,:3] = arm.pose()
            correction = wrist@np.linalg.inv(arm.kine.fk(self.joints(arm)))
            position,rotation = self.pose('broom')
            in_wrist = np.eye(4)
            in_wrist[:3,3] = wrist[:3,:3].T@(position-wrist[:3,3])
            in_wrist[:3,:3] = wrist[:3,:3].T@rotation
            samples = np.unique(np.linspace(0,len(path)-1,min(35,len(path)),dtype=int))
            front_positions = []
            for index in samples:
                brush = correction@arm.kine.fk(path[index])@in_wrist
                heights = brush[2,3]+BRISTLE_BASE@brush[2,:3]
                if heights.min()<TABLE_Z-.004 or (contact_motion and heights.min()>TABLE_Z+.015):
                    raise native.SweepUnreachable(
                        f'Planned contact path leaves the tabletop bristle band at '
                        f'{1000*(heights.min()-TABLE_Z):.1f} mm')
                if not contact_motion and brush[2,2]<.25:
                    raise native.SweepUnreachable('Planned brush approach rolls the bristles upward')
                if ((self.args.compact_motion or (self.args.hard and self.screen_brush_approach)) and not contact_motion
                        and (brush[1,3]<-.490 or brush[2,3]>TABLE_Z+.50)):
                    raise native.SweepUnreachable('Brush approach wraps behind the working side')
                front_positions.append(brush[:2,3]+brush[:2,:3]@native.BRUSH_FRONT)
            if contact_motion:
                points = np.asarray(front_positions)
                motion = points[-1]-points[0]
                distance = np.linalg.norm(motion)
                if distance>.008:
                    direction = motion/distance
                    longitudinal = (points-points[0])@direction
                    lateral = (points-points[0])@np.array([-direction[1],direction[0]])
                    if (np.max(np.abs(lateral))>.008 or
                            longitudinal.min()<-.006 or longitudinal.max()>distance+.006):
                        raise native.SweepUnreachable('Planned contact leaves the front sweep lane')
            return
        if self.held!='broom_shovel' or phase not in (
                'reposition_pan','place_near_block','raise_pan_above_blocks'):
            return
        measured = np.eye(4)
        measured[:3,3],measured[:3,:3] = arm.pose()
        fk_start = arm.kine.fk(self.joints(arm))
        correction = measured@np.linalg.inv(fk_start)
        pan_position,pan_rotation = self.pose('broom_shovel')
        pan_in_wrist = np.eye(4)
        pan_in_wrist[:3,3] = measured[:3,:3].T@(pan_position-measured[:3,3])
        pan_in_wrist[:3,:3] = measured[:3,:3].T@pan_rotation
        loose = [(name,self.pose(name)) for name in native.CUBES if name not in self.carried_cubes]
        payload_bounds = list(PAN_PAYLOAD_BOUNDS)
        for name in self.carried_cubes:
            position,rotation = self.pose(name)
            center = pan_rotation.T@(position-pan_position)
            extent = CUBE_HALF*np.abs(pan_rotation.T@rotation).sum(axis=1)
            payload_bounds.append((center-extent,center+extent))
        payload_points = np.array([point for low,high in payload_bounds for point in product(*zip(low,high))])
        samples = np.unique(np.linspace(0,len(path)-1,min(25,len(path)),dtype=int))
        for sample_number,index in enumerate(samples):
            wrist = correction@arm.kine.fk(path[index])
            pan = wrist@pan_in_wrist
            position,rotation = pan[:3,3],pan[:3,:3]
            if self.carried_cubes and rotation[2,2]<.968:
                raise native.SweepUnreachable('Loaded dustpan trajectory tilts more than 14.5 degrees')
            if min(payload_points@rotation[2]+position[2])<TABLE_Z-.003:
                raise native.SweepUnreachable('Carried dustpan trajectory crosses the table surface')
            # Allow an already contacted cube to separate at the start
            # of a vertical departure. Never move a low pan through it.
            if (phase=='raise_pan_above_blocks' and sample_number<3 and
                    np.linalg.norm(position[:2]-pan_position[:2])<.004):
                continue
            for name,(cube_position,cube_rotation) in loose:
                local = rotation.T@(cube_position-position)
                extent = CUBE_HALF*np.abs(rotation.T@cube_rotation).sum(axis=1)
                if any(np.all(np.minimum(high,local+extent)-
                              np.maximum(low,local-extent)>.0015)
                       for low,high in payload_bounds):
                    raise native.SweepUnreachable(f'Carried dustpan path intersects loose {name}')

    def __init__(self, args, app, layout, result, session=None):
        self.brush_arm = self.pan_arm = None
        self.hard_transit_tracking_phases = set()
        self.hard_early_contact = set()
        self.hard_early_preparation = set()
        self.hard_prepared_blocks = set()
        self.hard_unreachable_pan_strokes = defaultdict(int)
        self.strict_brush_flank_screening = False
        self.carried_cubes = ()
        self.pan_grip_deviation_ticks = 0
        self.brush_height_deviation_ticks = 0
        self.previous_sweep_brush = None
        super().__init__(args,app,layout,result,session)
        result['sweep_motion_protocol'] = (
            args.physics_source.get('sweep_motion_protocol') if args.replay else MOTION_PROTOCOL)
        source = json.loads((args.layout_root/('action_roles.json' if args.hard else 'clean_action_roles.json')).read_text())
        self.roles = source[f'{args.layout_id:03}']
        self.pan_observations = json.loads((args.layout_root/'human_pan_hints.json').read_text())[f'{args.layout_id:03}']
        original = json.loads((args.layout_root/'source'/f'{args.layout_id:03}.json').read_text())
        self.source_poses = original['poses']
        if any(item['source_id'] != result['source_id'] for item in (self.roles,self.pan_observations)):
            raise RuntimeError('Human action roles and layout come from different sessions')
        staging_review = native.ROOT/'reports/motion_quality/rejected_staging.json'
        reviewed = json.loads(staging_review.read_text()) if staging_review.is_file() else {}
        self.reviewed_pan_placements = reviewed.get(result['source_id'],[])
        result['reviewed_pan_placements'] = self.reviewed_pan_placements
        trial_path = native.ROOT/'reports/motion_quality/staging_trials.json'
        trials = json.loads(trial_path.read_text()).get(result['source_id'],{}) if trial_path.is_file() else {}
        self.rejected_pan_trials = trials.get('rejected',[])
        self.pan_targets_needing_full_preflight = {trial['cube'] for trial in self.rejected_pan_trials}
        if args.prior_unreachable and not args.replay:
            earlier = json.loads(args.prior_unreachable.read_text())
            error = earlier.get('error','')
            self.pan_targets_needing_full_preflight.update(
                name for name in native.CUBES if f'after placing the dustpan for {name}' in error)
        proven_path = native.ROOT/'reports/motion_quality/productive_staging.json'
        proven = json.loads(proven_path.read_text()) if proven_path.is_file() else {}
        self.proven_pan_placements = [*proven.get(result['source_id'],[]),*trials.get('productive',[])]
        self.offline_brush_headings = []
        self.historical_brush_headings = []
        offline = native.ROOT/'reports/motion_quality/rank_030_grips.jsonl'
        planning = not args.replay or args.resume_held_sweep
        if not args.hard and args.layout_id==30 and offline.is_file() and planning:
            self.offline_brush_headings = [json.loads(line) for line in offline.read_text().splitlines()]
            result['offline_sweep_headings_file'] = str(offline.relative_to(native.ROOT))
        historical = native.ROOT/'reports/motion_quality/rank_remaining_headings.jsonl'
        if historical.is_file() and planning:
            with historical.open() as stream:
                for line in stream:
                    if not line.endswith('\n'):
                        break
                    row = json.loads(line)
                    if row['episode']==args.layout_id:
                        self.historical_brush_headings = row['guides']
                        result['historical_sweep_headings_file'] = str(historical.relative_to(native.ROOT))
                        break
        self.failed_brush_landings = []
        self.shallow_pan_pushes = set()
        self.proven_preparations = set()
        self.recorded_brush_clearances = ()
        self.recorded_sweep_order = ()
        if planning:
            attempts = native.ROOT/('reports/hard_batch/attempts' if args.hard else 'reports/clean_batch/human_attempts')
            histories = sorted(attempts.glob(f'{args.layout_id:03d}_*/physics/result.json'),reverse=True)
            if args.compact_motion:
                suite = 'hard' if args.hard else 'clean'
                retries = native.ROOT/'reports/motion_review_074'/suite/f'episode_{args.layout_id:03d}'
                histories = sorted(retries.glob('*/physics/result.json'),reverse=True)[:6] + histories
                folder = args.layout_reference or retries/'reference'
                saved = folder/'result.json'
                if saved.is_file():
                    reference = json.loads(saved.read_text())
                    if reference.get('source_id')==result['source_id']:
                        self.recorded_sweep_order = tuple(dict.fromkeys(
                            event['phase'].split(':')[1] for event in reference['events']
                            if event['phase'].startswith('contact:')))
                        self.recorded_brush_clearances = recorded_clearance_joints(
                            folder,reference,self.roles['brush_arm'])
                        for placement in reference.get('pan_follow',[]):
                            candidate = dict(cube=placement['cube'],requested=placement['requested'])
                            if candidate not in self.proven_pan_placements:
                                self.proven_pan_placements.append(candidate)
            for history in histories[:12]:
                previous = json.loads(history.read_text())
                preflight = previous.get('stroke_preflight',[])
                error = str(previous.get('error',''))
                if args.hard:
                    if previous.get('layout_sha256')==result['layout_sha256']:
                        placements=previous.get('pan_follow',[])
                        seated={event['cube'] for event in previous.get('technique',{}).get('swept',[])}
                        for placement in placements:
                            if placement['cube'] in seated:
                                candidate=dict(cube=placement['cube'],requested=placement['requested'])
                                if candidate not in self.proven_pan_placements:
                                    self.proven_pan_placements.append(candidate)
                        if placements and not previous.get('success'):
                            last=placements[-1]
                            failed_name=last['cube']
                            if (f'after placing the dustpan for {failed_name}' in error or
                                    'Brush lost in approach_stroke' in error):
                                candidate=dict(cube=failed_name,requested=last['requested'])
                                if candidate not in self.rejected_pan_trials:
                                    self.rejected_pan_trials.append(candidate)
                    for name in native.CUBES:
                        if f'after placing the dustpan for {name}' in error:
                            self.hard_unreachable_pan_strokes[name] += 1
                    self.hard_early_preparation.update(item['cube'] for item in
                        previous.get('human_sweep_retries',[])
                        if item.get('error','').startswith('No verified dustpan staging'))
                    if previous.get('strict_success') and not previous.get('success'):
                        self.hard_early_contact.update(name for name,contact in
                            previous.get('brush_contact',{}).items()
                            if contact['samples']<2 or contact['travel_near_brush_m']<=.006)
                    self.hard_transit_tracking_phases.update(phase for phase in (
                        'steady_pan_approach','approach_broom','reposition_pan','approach_stroke',
                        'clear_brush_for_pan','withdraw_brush','raise_pan_above_blocks','place_near_block') if f'{phase}: tracking' in error)
                self.pan_targets_needing_full_preflight.update(
                    name for name in native.CUBES if f'after placing the dustpan for {name}' in error)
                matching_layout = previous.get('layout_sha256')==result['layout_sha256']
                if ((args.compact_motion and matching_layout)
                        or (not args.compact_motion and (args.hard or args.layout_id==25))):
                    collected = {event['cube'] for event in previous.get('technique',{}).get('swept',[])}
                    productive = [move for move in previous.get('preparatory_sweeps',[])
                                  if move['cube'] in collected and move['travel_m']>.040]
                    self.proven_preparations.update(move['cube'] for move in productive)
                if args.hard and 'Sustained brush-side contact' in error:
                    self.strict_brush_flank_screening = True
                    self.brush_yaw_offsets = tuple(yaw for yaw in self.brush_yaw_offsets if abs(yaw)<=26)
                if 'Brush lost in approach_stroke' in error:
                    self.screen_brush_approach = True
                    if args.hard:
                        self.hard_transit_tracking_phases.add('approach_stroke')
                if preflight and 'Dustpan grip was lost during a sweep' in error:
                    self.shallow_pan_pushes.add(preflight[-1]['cube'])
                    self.pan_targets_needing_full_preflight.add(preflight[-1]['cube'])
                if not preflight or not any(
                        reason in error for reason in (
                            'lower_brush: tracking','approach_stroke: tracking',
                            'Brush lost in approach_stroke',
                            'Dustpan grip was lost during a sweep',
                            'Measured bristles lifted above the block contact band')):
                    continue
                attempted = preflight[-1]
                self.pan_targets_needing_full_preflight.add(attempted['cube'])
                selected = next((variant for variant in reversed(attempted['variants'])
                                 if variant.get('passed')),None)
                if selected:
                    self.failed_brush_landings.append(
                        (attempted['cube'],np.asarray(attempted['start']),np.asarray(attempted['end']),selected))
            if self.failed_brush_landings:
                self.brush_pitch_candidates = (*self.brush_pitch_candidates,13.)
        self.technique = dict(profile='human_bimanual_sweep_final', source_roles=self.roles,
            acquired={}, released={}, swept=[], brushed_while_holding_pan=0,
            gripper_loss_samples=0, max_pan_grip_drift_m=0., motion_profile='fast_transit_final',
            front_brush=dict(profile='leading_bristle_face',max_yaw_offset_deg=max(self.brush_yaw_offsets),
                samples={name:0 for name in native.CUBES},
                side_samples={name:0 for name in native.CUBES}))
        result['technique'] = self.technique
        result['expert_sha256'] = {
            filename:hashlib.sha256((Path(__file__).parent/filename).read_bytes()).hexdigest()
            for filename in ('human_sweep_expert.py','mobile_pan_expert.py','steady_pan_expert.py','human_collision.py')
        }

    def verify_contact(self):
        if (self.held=='broom' and self.pan_arm is not None and
                self.brush_arm.phase.startswith('contact:')):
            broom,rotation = self.pose('broom')
            counts = self.technique['front_brush']['samples']
            side_counts = self.technique['front_brush']['side_samples']
            for name in native.CUBES:
                previous = self.previous_cubes[name]
                if previous is None:
                    continue
                cube,cube_rotation = self.pose(name)
                local = rotation.T@(cube-broom)
                travel = rotation.T@(cube-previous)
                extent = CUBE_HALF*np.abs(rotation.T@cube_rotation).sum(axis=1)
                distance = np.linalg.norm(travel)
                if not (local[2]+extent[2]>-.003 and local[2]-extent[2]<.020):
                    continue
                if (travel[0]>.00006 and travel[0]>.55*distance
                        and .069<local[0] and local[0]-extent[0]<.075
                        and local[0]+extent[0]>.067 and abs(local[1])<.034):
                    counts[name] += 1
                elif (.046<local[0]<.070 and .042<abs(local[1])<.062
                        and abs(local[1])-extent[1]<.045 and abs(travel[1])>.78*distance
                        and abs(travel[1])>.00012):
                    side_counts[name] += 1
        super().verify_contact()

    def check_active_bristle_height(self, replay_row):
        if (replay_row is not None or self.brush_arm is None or self.held!='broom'
                or not self.brush_arm.phase.startswith('contact:')):
            self.previous_sweep_brush = None
            self.brush_height_deviation_ticks = 0
            return
        position,rotation = self.pose('broom')
        edge_height = (position[2]+BRISTLE_BASE@rotation[2,:]).min()
        previous = self.previous_sweep_brush
        self.previous_sweep_brush = position.copy()
        moving = previous is not None and np.linalg.norm(position[:2]-previous[:2])>.00018
        too_high = edge_height>TABLE_Z+.017
        if moving and too_high:
            self.brush_height_deviation_ticks += 1
        elif not too_high:
            self.brush_height_deviation_ticks = 0
        if self.brush_height_deviation_ticks>=12:
            self.result['bristle_tracking_failure'] = dict(
                phase=self.brush_arm.phase,step=self.step_count,
                edge_height_m=float(edge_height-TABLE_Z),brush_position=position.tolist(),
                brush_up_dot=float(rotation[2,2]))
            raise RuntimeError('Measured bristles lifted above the block contact band during the stroke')

    def stroke(self,arm,name,start,end,height,approach_height=.065,*,runup=.036,preferred_configuration=None):
        if (self.args.compact_motion and not self.args.hard and self.args.layout_id==44
                and self.held=='broom'):
            self.calibrate_brush_grip(arm)
        begin = self.step_count
        initial = self.pose(name)[0]
        samples = self.technique['front_brush']['samples']
        previous_contact = samples[name]
        recovered = False
        try:
            super().stroke(arm,name,start,end,height,approach_height,runup=runup,
                           preferred_configuration=preferred_configuration)
        except native.BrushPoseChanged:
            # The native recovery has already withdrawn a still-held brush and
            # measured its new grip. Keep a completed push if contact was useful.
            recovered = True
        except native.SweepUnreachable as exc:
            if self.step_count>begin:
                raise RuntimeError(f'Brush stroke for {name} diverged after approach: {exc}') from exc
            raise
        travel = float(np.linalg.norm(self.pose(name)[0][:2]-initial[:2]))
        frontal = samples[name]-previous_contact
        if recovered and (travel<.018 or frontal<4):
            raise RuntimeError(f'Brush grip changed before a useful front push of {name}')
        if travel<.006 and frontal<4:
            raise RuntimeError(f'Executed front sweep did not move or engage {name}')
        self.result.setdefault('measured_sweep_motion',[]).append(
            dict(cube=name,start=begin,end=self.step_count,target_travel_m=travel,
                 front_samples=frontal,grip_recalibrated=recovered))

    def step(self, replay_row=None):
        super().step(replay_row)
        self.check_active_bristle_height(replay_row)
        if self.pan_arm is None or self.brush_arm is None:
            return
        if self.held != 'broom' or not self.brush_arm.phase.startswith('contact:'):
            self.pan_grip_deviation_ticks = 0
            return
        if self.step_count%4:
            return
        self.technique['brushed_while_holding_pan'] += 1
        hp,hr=self.pan_arm.pose()
        pp,_=self.pose('broom_shovel')
        drift=float(np.linalg.norm(pp-(hp+hr@self.pan_link_offset)))
        fingers=self.pan_arm.robot.get_joint_positions()[self.pan_arm.grip]
        self.technique['max_pan_grip_drift_m']=max(self.technique['max_pan_grip_drift_m'],drift)
        # Tolerate one brief deflection in the compliant grip. A fully
        # closed finger pair, large displacement or sustained slip is a loss.
        self.pan_grip_deviation_ticks = self.pan_grip_deviation_ticks+1 if drift>.027 else 0
        if min(fingers) < .0052 or drift > .040 or self.pan_grip_deviation_ticks >= 5:
            self.technique['gripper_loss_samples'] += 1
            raise RuntimeError('Dustpan grip was lost during a sweep')

    def human_pan_headings(self, name):
        cube = np.asarray(self.source_poses[name]['position_m'])
        matched = []
        for observation in self.pan_observations['candidates']:
            yaw = observation['pan_mouth_yaw_rad']
            delta = cube-np.asarray(observation['pan_source_xy_m'])
            direction = np.array([np.cos(yaw),np.sin(yaw)])
            along = float(delta@direction)
            lateral = float(delta@np.array([-direction[1],direction[0]]))
            if observation['shape_score']>=.82 and .049<along<.171 and abs(lateral)<.062:
                matched.append((abs(lateral)+.3*abs(along-.10),yaw+np.pi,observation['frame_idx']))
        matched.sort()
        selected = []
        for _,heading,frame_index in matched:
            if any(abs(np.angle(np.exp(1j*(heading-other))))<.20 for other in selected):
                continue
            selected.append(heading)
            self.result.setdefault('human_pan_heading_hints',{}).setdefault(name,[]).append(
                dict(source_frame=frame_index,pan_heading_rad=heading))
            if len(selected)==2:
                break
        return selected

    def offline_sweep_headings(self,name):
        grasp = self.result['grasp']
        matched = [row for row in self.historical_brush_headings
                   if abs(row['pitch']-grasp['wrist_pitch_deg'])<=8.
                   and abs(row['grip']-grasp['handle_grip_x_m'])<=.005
                   and abs(np.angle(np.exp(1j*(row['twist']-grasp['wrist_flip_rad']))))<=.15]
        if matched and matched[0]['headings'][name]:
            return matched[0]['headings'][name][:4]
        flipped = np.cos(grasp['wrist_flip_rad'])<0.
        options = [row for row in self.offline_brush_headings if row['flipped']==flipped]
        if not options:
            return ()
        nearest = min(options,key=lambda row:(
            abs(row['pitch']-grasp['wrist_pitch_deg']),abs(row['grip']-grasp['handle_grip_x_m'])))
        return nearest['headings'][name]

    def clear_brush_for_pan(self, brush, *, use_reference=False):
        # T32 also parks the inactive arm before replanning through a shared workspace.
        # Keep the brush grasp closed and lift it toward the brush-side workspace.
        current, orientation = brush.pose()
        pan, _ = self.pose('broom_shovel')
        side = -1. if brush.index == 0 else 1.
        safe_x = side * max(.20, min(.29, abs(pan[0])+.10))
        # A held broom extends toward the shared workspace after a sweep.
        # Park farther toward its own arm when the loaded pan is near center.
        parking_x = side*.25 if abs(pan[0])<.085 else safe_x
        first = np.array([parking_x,-.19,max(current[2]+.032,TABLE_Z+.22)])
        fallback = (() if parking_x==safe_x else (np.r_[safe_x,first[1:]],))
        raised_pan_clearance = ()
        if self.result.get('pan_lift_before_brush'):
            raised_pan_clearance = (np.array([side*.305,-.13,max(current[2]+.035,TABLE_Z+.235)]),)
        positions = (
            *raised_pan_clearance,first,*fallback,
            np.array([safe_x, -.13, max(current[2]+.038,TABLE_Z+.25)]),
            current + np.array([side*.09, -.06, .08]),
            current + native.UP*.11,
        )
        if self.args.compact_motion:
            broom,broom_rotation = self.pose('broom')
            front = broom[:2]+broom_rotation[:2,:3]@native.BRUSH_FRONT
            if side*front[0]<.155:
                outward = np.clip(.175-side*front[0],.05,.15)
                positions = (current+np.array([side*outward,-.035,.085]),
                             current+native.UP*.090,*positions)
            else:
                positions = (current+native.UP*.045,*positions)
        options = [(target,orientation,None) for target in positions]
        if use_reference and self.recorded_brush_clearances:
            q = self.joints(brush)
            wrist = np.eye(4)
            wrist[:3,3],wrist[:3,:3] = current,orientation
            correction = wrist@np.linalg.inv(brush.kine.fk(q))
            known = []
            for saved in self.recorded_brush_clearances:
                goal = brush.kine.nearest_equivalent(saved,q)
                target = correction@brush.kine.fk(goal)
                known.append((target[:3,3],target[:3,:3],goal))
            options = known+options
        swivel_target = np.array([safe_x,-.149,max(current[2]+.075,TABLE_Z+.24)])
        options += [(swivel_target,native.rot(angle)@orientation,None) for angle in (-.48,.48)]
        phase = 'clear_brush_for_pan'
        for index,(target,target_rotation,goal) in enumerate(options):
            begin = self.step_count
            try:
                path = None
                if goal is not None:
                    path = self.curobo_backend.plan_carried_joint_goal(
                        brush.index,self.joints(brush),goal,phase,self.held,
                        target.tolist()+quaternion(target_rotation),'recorded_clearance_joint_goal')
                    if path is None:
                        raise native.SweepUnreachable('Could not reach the recorded brush clearance')
                self.motion(brush,phase,target,target_rotation,.22 if index==0 else .17,planned_path=path)
            except RuntimeError as exc:
                if self.step_count!=begin:
                    raise
                self.result.setdefault('brush_clearance_retries',[]).append(
                    dict(step=self.step_count,position=target.tolist(),reason=str(exc)[:200]))
                continue
            self.result.setdefault('brush_clearance',[]).append(
                dict(step=self.step_count,arm=brush.index,position=target.tolist()))
            self.calibrate_brush_grip(brush)
            return
        raise native.SweepUnreachable('No collision-free brush clearance position')

    def bring_block_toward_pan(self, brush, name, *, keep_pan=False):
        # Same tool and grasp as the final push: move a distant cube into
        # the shared workspace while the other arm keeps the dustpan ready.
        start, _ = self.pose(name)
        pan, rotation = self.pose('broom_shovel')
        mouth = pan[:2]+rotation[:2,0]*.11
        center = np.array([.015 if brush.index==0 else -.015,-.083])
        goal = mouth if keep_pan or np.linalg.norm(mouth-center)<.16 else center
        align_in_front = False
        if keep_pan and not self.args.hard and self.args.layout_id==30:
            local = native.local_coordinates((pan,rotation),start)
            align_in_front = .105<local[0]<.22 and .045<abs(local[1])<.13
            if align_in_front:
                goal = pan[:2]+rotation[:2,0]*local[0]
            elif .05<local[0]<.16 and .045<abs(local[1])<.105:
                # Keep the brush ahead of the side wall while lining up the block.
                lane = np.array([max(.081,local[0]+.012),np.copysign(.016,local[1])])
                goal = pan[:2]+rotation[:2,:2]@lane
        direct = goal-start[:2]
        choices = (direct,.55*direct+np.array([0.,-.08]),
                   .75*direct+np.array([0.,.085]))
        candidates = [(direction,0.) for direction in choices]
        if (self.args.hard and name in self.hard_early_preparation) or (
                not self.args.hard and self.args.layout_id in (6,12,30,44,54,61)):
            candidates.extend((direction,lane) for lane in (-.012,.012) for direction in choices)
            candidates.extend((native.rot(angle)[:2,:2]@direct,0.) for angle in (-1.05,1.05))
        if align_in_front:
            candidates = [(native.rot(angle)[:2,:2]@direct,lane)
                          for angle in (0.,.20,-.20) for lane in (0.,-.010,.010)]
        for direction,lane in candidates:
            distance = np.linalg.norm(direction)
            if distance < .045:
                continue
            start,_ = self.pose(name)
            offset = np.array([-direction[1],direction[0]])*(lane/distance)
            line_start = start[:2]+offset
            end = line_start + direction*min(.085,distance*.65)/distance
            try:
                self.stroke(brush,name,line_start,end,.004,approach_height=.048,runup=.022)
            except native.PanReseatNeeded:
                raise
            except native.SweepUnreachable:
                continue
            self.wait(.08)
            movement = float(np.linalg.norm(self.pose(name)[0][:2]-start[:2]))
            self.result.setdefault('preparatory_sweeps',[]).append(
                dict(cube=name,step=self.step_count,travel_m=movement))
            if movement > .018:
                return True
        return False

    def stage_for_sweep(self, holder, brush, name, preferred):
        if (self.args.compact_motion and not self.args.hard and self.args.layout_id==44
                and self.held=='broom'):
            self.calibrate_brush_grip(brush)
        before = self.step_count
        try:
            return self.close_pan_distance(holder,brush,name,preferred)
        except native.SweepUnreachable as exc:
            reason = str(exc)
            blocked = any(word in reason for word in (
                'reposition_pan','No full cuRobo stroke','Could not lift the dustpan clear'))
            payload_collision = 'Carried dustpan path intersects loose' in reason
            if not self.args.compact_motion or self.step_count!=before or not blocked or payload_collision:
                raise
            events = self.result['events']
            if events and events[-1]['arm']==brush.index and events[-1]['phase']=='clear_brush_for_pan':
                raise
        # Try the measured brush pose first. Move it only when it blocks a pan route.
        self.clear_brush_for_pan(brush,use_reference=True)
        return self.close_pan_distance(holder,brush,name,preferred)

    def try_current_pan_position(self, brush, name):
        pan = self.pose('broom_shovel')
        local = native.local_coordinates(pan,self.pose(name)[0])
        if (pan[0][2] > TABLE_Z+.0032 or pan[1][2,2] < .994 or
                not (.055 < local[0] < .145 and abs(local[1]) < .044)):
            return False
        begin = self.step_count
        try:
            self.sweep_current_block(brush,name)
        except native.PanReseatNeeded:
            raise
        except native.SweepUnreachable:
            return False
        finally:
            if not self.args.compact_motion and self.step_count>begin:
                self.clear_brush_for_pan(brush)
        return True

    def finish_near_ramp(self, brush, name, *, park=True):
        pan = self.pose('broom_shovel')
        center, rotation = pan
        cube, _ = self.pose(name)
        local = native.local_coordinates(pan,cube)
        if not (center[2] < TABLE_Z+.004 and rotation[2,2] > .993
                and .016 < local[0] < .064 and abs(local[1]) < .040):
            return False

        occupied = [native.local_coordinates(pan,self.pose(other)[0])[:2]
                    for other in native.CUBES if other != name
                    and native.in_pan(pan,self.pose(other))]
        # Aim the bristle face deeper than the lip and leave clearance for
        # the block ahead of it. Limit redirection to the current lane.
        lane = float(np.clip(local[1],-.018,.018))
        outer_lane = float(np.copysign(.034,local[1]))
        lanes = (lane,0.,outer_lane)
        pockets = [np.array([depth,lane]) for lane in dict.fromkeys(lanes)
                   for depth in (-.014,-.022,.002,.012)]
        free = [point for point in pockets if all(
            np.linalg.norm(point+[-.012,0.]-other) > .024 for other in occupied)]
        begin = self.step_count
        try:
            for point in free:
                target = center[:2]+rotation[:2,:2]@point
                try:
                    self.stroke(brush,name,cube[:2],target,.0075,approach_height=.048)
                except native.PanReseatNeeded:
                    raise
                except native.SweepUnreachable:
                    if self.step_count > begin:
                        break
                    continue
                self.wait(.10)
                seated = native.in_pan(self.pose('broom_shovel'),self.pose(name))
                self.result.setdefault('front_ramp_followup',[]).append(
                    dict(cube=name,step=self.step_count,target_local=point.tolist(),seated=seated))
                return seated
        finally:
            if park and not self.args.compact_motion and self.step_count > begin:
                self.clear_brush_for_pan(brush)
        return False

    def sweep_remaining(self, holder, brush, *, brush_parked=False):
        order = list(self.roles['sweep_order'])
        if not order and not self.args.hard and self.args.layout_id==30:
            order = list(self.recorded_sweep_order)
        if self.args.hard:
            hints = json.loads((native.ROOT/'inputs/hard/source_sweep_order.json').read_text())
            observed = hints.get(f'{self.args.layout_id:03}', {})
            if observed.get('source_id') == self.result['source_id']:
                order.append(observed['observed_first_contained_cube'])
                self.result['source_sweep_order_observation'] = observed
            if self.hard_early_contact:
                order = sorted(self.hard_early_contact)+[
                    name for name in order if name not in self.hard_early_contact]
                self.result['hard_early_contact_after_indirect_capture'] = sorted(self.hard_early_contact)
        brush_position,_ = self.pose('broom')
        unknown = [name for name in native.CUBES if name not in order]
        base = brush.kine.base[:2,3]
        # Where the human sweep order is unknown, handle the farthest block
        # while the empty dustpan still has the widest range of safe poses.
        if self.args.near_sweep_first:
            unknown.sort(key=lambda name: np.linalg.norm(self.pose(name)[0][:2]-brush_position[:2]))
        else:
            unknown.sort(key=lambda name: -np.linalg.norm(self.pose(name)[0][:2]-base))
        order += unknown
        self.result['planned_sweep_order'] = order
        self.result['near_sweep_first'] = self.args.near_sweep_first
        if not brush_parked and not self.args.compact_motion:
            self.clear_brush_for_pan(brush)
        for phase in range(3):
            pan=self.pose('broom_shovel')
            remaining=[name for name in order if not native.in_pan(pan,self.pose(name))]
            if not remaining:
                return
            for name in remaining:
                if native.in_pan(self.pose('broom_shovel'),self.pose(name)):
                    continue
                try:
                    if self.result.get('pan_follow') and (
                            self.finish_near_ramp(brush,name) or
                            self.try_current_pan_position(brush,name)):
                        self.technique['swept'].append(dict(cube=name,step=self.step_count,
                            brush_arm=brush.index,pan_arm=holder.index))
                        continue
                    block_distance = np.linalg.norm(self.pose(name)[0][:2]-base)
                    prepare_far_block = (name not in self.hard_prepared_blocks
                        and (block_distance > .56 or abs(self.pose(name)[0][0]) > .175)
                        and (self.hard_unreachable_pan_strokes[name] >= 2
                             or name in self.hard_early_preparation))
                    pan=self.pose('broom_shovel')
                    contained = sum(native.in_pan(pan,self.pose(other)) for other in native.CUBES)
                    hold_loaded_pan = (self.args.compact_motion and not self.args.hard
                                      and self.args.layout_id in (30,44) and contained>0)
                    keep_pan=(self.args.hard and contained>=2) or hold_loaded_pan
                    proven_prep = self.args.compact_motion and name in self.proven_preparations
                    preposition = hold_loaded_pan or proven_prep or prepare_far_block or (
                            self.result.get('pan_follow') and name in self.proven_preparations)
                    if preposition and (not self.args.compact_motion or keep_pan or proven_prep):
                        self.proven_preparations.discard(name)
                        if prepare_far_block:
                            self.hard_prepared_blocks.add(name)
                        begin = self.step_count
                        try:
                            moved=self.bring_block_toward_pan(brush,name,keep_pan=keep_pan)
                        finally:
                            if not self.args.compact_motion and self.step_count>begin:
                                self.clear_brush_for_pan(brush)
                        already_seated=native.in_pan(self.pose('broom_shovel'),self.pose(name))
                        if already_seated or (keep_pan and moved and (
                                self.finish_near_ramp(brush,name) or
                                self.try_current_pan_position(brush,name))):
                            self.technique['swept'].append(dict(cube=name,step=self.step_count,
                                brush_arm=brush.index,pan_arm=holder.index))
                            continue
                    try:
                        self.stage_for_sweep(holder,brush,name,preferred=bool(phase))
                    except native.SweepUnreachable as exc:
                        far_layout_retry = (self.args.compact_motion and not self.args.hard
                            and self.args.layout_id==44 and abs(self.pose(name)[0][0])>.175
                            and str(exc).startswith('No verified dustpan staging'))
                        if (phase < 1 and name not in self.hard_early_preparation and
                                not (self.args.compact_motion and (prepare_far_block or far_layout_retry))):
                            raise
                        if (str(exc).startswith('Could not lift the dustpan clear')
                                and self.result.get('pan_follow')):
                            begin = self.step_count
                            try:
                                self.sweep_one(brush,name)
                            except native.PanReseatNeeded:
                                raise
                            except native.SweepUnreachable:
                                pass
                            finally:
                                if not self.args.compact_motion and self.step_count>begin:
                                    self.clear_brush_for_pan(brush)
                            if native.in_pan(self.pose('broom_shovel'),self.pose(name)):
                                self.technique['swept'].append(dict(cube=name,step=self.step_count,
                                    brush_arm=brush.index,pan_arm=holder.index))
                                continue
                        begin = self.step_count
                        try:
                            moved = self.bring_block_toward_pan(brush,name)
                        finally:
                            if not self.args.compact_motion and self.step_count>begin:
                                self.clear_brush_for_pan(brush)
                        if not moved:
                            raise
                        if native.in_pan(self.pose('broom_shovel'),self.pose(name)):
                            continue
                        self.stage_for_sweep(holder,brush,name,preferred=True)
                    begin = self.step_count
                    used_ramp_followup = False
                    try:
                        try:
                            self.sweep_current_block(brush,name)
                        except native.SweepUnreachable as exc:
                            if self.step_count==begin:
                                raise RuntimeError(f'Front stroke unreachable after placing the dustpan for {name}') from exc
                            if isinstance(exc,native.PanReseatNeeded):
                                raise
                            used_ramp_followup = self.finish_near_ramp(brush,name,park=False)
                            if phase == 0 and not used_ramp_followup:
                                raise
                            if not used_ramp_followup:
                                try:
                                    self.sweep_one(brush,name)
                                except native.PanReseatNeeded:
                                    raise
                                except native.SweepUnreachable:
                                    self.bring_block_toward_pan(brush,name)
                                if not native.in_pan(self.pose('broom_shovel'),self.pose(name)):
                                    raise native.SweepUnreachable(f'Follow-up stroke did not seat {name}')
                        current_pan = self.pose('broom_shovel')
                        location = native.local_coordinates(current_pan,self.pose(name)[0])
                        if (not self.args.compact_motion and not used_ramp_followup
                                and location[0]>.018 and any(
                                not native.in_pan(current_pan,self.pose(other))
                                for other in native.CUBES if other!=name)):
                            self.finish_near_ramp(brush,name,park=False)
                    finally:
                        if not self.args.compact_motion and self.step_count>begin:
                            self.clear_brush_for_pan(brush)
                except native.PanReseatNeeded:
                    raise RuntimeError('The held dustpan left the tabletop sweep area')
                except native.SweepUnreachable as exc:
                    self.result.setdefault('human_sweep_retries',[]).append(
                        dict(cube=name,step=self.step_count,error=str(exc)))
                else:
                    self.technique['swept'].append(dict(cube=name,step=self.step_count,
                        brush_arm=brush.index,pan_arm=holder.index))
        pan=self.pose('broom_shovel')
        if not all(native.in_pan(pan,self.pose(name)) for name in native.CUBES):
            self.result['incomplete_state'] = self.snapshot()
            raise native.SweepUnreachable('Fixed-role bimanual sweeps did not collect every block')

    def replay_human_sweep(self):
        source = self.args.physics_source
        technique = source.get('technique', {})
        continuation = (self.args.resume_pan_retreat or self.args.resume_tool_return or
                        self.args.resume_held_sweep or self.args.recheck_physical)
        if ((not technique.get('passed') and not continuation)
                or technique.get('source_roles') != self.roles
                or technique.get('motion_profile') != self.technique['motion_profile']):
            raise RuntimeError('Replay source must pass the current human technique and speed checks')
        holder = self.arms[self.roles['pan_arm']]
        brush = self.arms[self.roles['brush_arm']]
        acquired = technique['acquired']
        released = technique['released']
        events = defaultdict(list)
        placements = defaultdict(list)
        for event in source['events']:
            events[event['step']].append(event)
        for placement in source['pan_follow']:
            placements[placement['step']].append(placement)
        self.result['events'] = deepcopy(source['events'])
        self.result['stroke_preflight'] = deepcopy(source['stroke_preflight'])
        self.result['executed_timing'] = deepcopy(source.get('executed_timing',[]))
        if self.args.resume_held_sweep:
            self.result['grasp'] = deepcopy(source['grasp'])
            self.result['measured_sweep_motion'] = deepcopy(source.get('measured_sweep_motion',[]))
            self.result['pan_stroke_checks'] = deepcopy(source.get('pan_stroke_checks',[]))
        self.result['pan_follow'] = []
        self.technique.update(acquired=acquired.copy(),released=released.copy(),
                              swept=deepcopy(technique['swept']))

        # Hard replay keeps the measured outcome and contact checks even when
        # the held pan shifts slightly within its verified approach corridor.
        placement_tolerance = .020 if self.args.hard else .014
        with native.open_replay_controls(self.args.replay) as controls:
            for line in controls:
                for event in events[self.step_count]:
                    arm = self.arms[event['arm']]
                    arm.phase, arm.target = event['phase'], event['target']
                if self.step_count == acquired['pan']:
                    hp, hr = holder.pose()
                    pp, _ = self.pose('broom_shovel')
                    self.pan_link_offset = hr.T@(pp-hp)
                if self.step_count == max(acquired.values()):
                    self.pan_arm,self.brush_arm = holder,brush
                if released and self.step_count == min(released.values()):
                    self.pan_arm = self.brush_arm = None
                self.step(json.loads(line))
                for placement in placements[self.step_count]:
                    position,_ = self.pose('broom_shovel')
                    drift = float(np.linalg.norm(position-np.asarray(placement['position'])))
                    if drift > placement_tolerance:
                        raise RuntimeError(f'Replayed pan placement drifted by {drift:.3f} m')
                    self.result['pan_follow'].append(dict(placement,replay_difference_m=drift))

    def clear_pan_for_brush(self, holder):
        start,orientation = holder.pose()
        side = -1. if holder.index==0 else 1.
        self.held = 'broom_shovel'
        for displacement in ([side*.085,-.045,.075],[side*.045,-.025,.10],[0.,-.065,.085]):
            try:
                self.motion(holder,'reposition_pan',start+np.asarray(displacement),orientation,.11)
            except RuntimeError:
                continue
            self.held = None
            return
        raise native.SweepUnreachable('Pan handle and brush approach require overlapping workspace')

    def lift_pan_before_brush_pickup(self, holder):
        # In 030 the parked arm leaves room for the holder to lift. Once
        # the brush is held, the same departure is blocked by its arm.
        position,rotation = self.pose('broom_shovel')
        wrist,wrist_rotation = holder.pose()
        self.held = 'broom_shovel'
        for displacement,change in self.pan_lift_targets(holder,rotation):
            if displacement[2]<.035:
                continue
            target = position+displacement+change@(wrist-position)
            before = self.step_count
            try:
                self.motion(holder,'raise_pan_above_blocks',target,change@wrist_rotation,.15)
            except RuntimeError:
                if self.step_count!=before:
                    raise
                continue
            self.result['pan_lift_before_brush'] = self.step_count
            break
        if self.result.get('pan_lift_before_brush'):
            # The person brings this tray across before sweeping. Retract the
            # raised holder before the brush arm occupies the crossing.
            wrist,wrist_rotation = holder.pose()
            side = -1. if holder.index==0 else 1.
            for displacement in ([side*.105,-.032,.085],[side*.080,-.018,.055]):
                before = self.step_count
                try:
                    self.motion(holder,'reposition_pan',wrist+displacement,wrist_rotation,.15)
                except RuntimeError:
                    if self.step_count!=before:
                        raise
                    continue
                self.result['pan_transfer_before_brush'] = self.step_count
                break
        self.held = None

    def grasp_broom(self, required_arm=None):
        if required_arm is None:
            return super().grasp_broom(required_arm)
        # These layouts reached the loose blocks only poorly after the
        # earliest alternate grasp put the tool in the reversed wrist branch.
        self.prefer_forward_grasp = not self.args.hard and self.args.layout_id in (6,12,23,26,54,61)
        direction = 1 if required_arm==0 else -1
        farthest = max(direction*self.pose(name)[0][0] for name in native.CUBES)
        pitches = self.args.grasp_pitches
        preserve_pitch_order = self.args.compact_motion and not self.args.hard and self.args.layout_id==44
        if farthest>.125 and not preserve_pitch_order:
            # A shallower wrist puts more of the held brush in the horizontal
            # plane, increasing its reach across the middle of the table.
            self.args.grasp_pitches = list(dict.fromkeys([47,55,62,*pitches]))
        try:
            return super().grasp_broom(required_arm)
        finally:
            self.args.grasp_pitches = pitches

    def check_brush_grasp_reach(self,arm,joints,wrist,rotation,brush,brush_rotation):
        if self.args.hard or self.args.layout_id not in (6,30,44):
            return
        link_position = rotation.T@(brush-wrist)
        link_rotation = rotation.T@brush_rotation
        config = self.configs[arm.index]
        mount = config['default_root_pos']+config['default_root_rot']
        planner = self.curobo_backend.planner
        cubes = [self.pose(name)[0] for name in native.CUBES]
        for cube in cubes:
            base_delta = cube[:2]-arm.kine.base[:2,3]
            nominal = np.arctan2(base_delta[1],base_delta[0])
            for angle in (0.,.42,-.42,.85,-.85,1.3,-1.3,2.1,-2.1,np.pi):
                yaw = nominal+angle
                brush_r = native.rot(yaw)
                link_r = brush_r@link_rotation.T
                forward = brush_r[:,0]
                start = np.r_[cube[:2]-.036*forward[:2],TABLE_Z+.008]
                current = joints
                for front in (start+native.UP*.035,start,start+.060*forward):
                    position = front-brush_r@native.BRUSH_FRONT-link_r@link_position
                    answer = planner.solve_ik_to_joint(current,position.tolist()+quaternion(link_r),mount)
                    if answer.get('status')!='Success':
                        break
                    current = np.asarray(answer['joint_value'])
                else:
                    break
            else:
                raise native.SweepUnreachable('The proposed grip cannot reach a front sweep for every block')

    def acquire_tools(self):
        holder = None
        try:
            holder = self.hold_pan(required_arm=self.roles['pan_arm'])
        except RuntimeError as exc:
            if 'could not safely reach the staged dustpan handle' not in str(exc):
                raise
            brush = self.grasp_broom(required_arm=self.roles['brush_arm'])
            self.technique['acquired']['brush'] = self.step_count
            self.clear_brush_for_pan(brush)
            self.held = None
            holder = self.hold_pan(required_arm=self.roles['pan_arm'])

        self.technique['acquired']['pan'] = self.step_count
        hp,hr = holder.pose()
        pp,_ = self.pose('broom_shovel')
        self.pan_link_offset = hr.T@(pp-hp)
        if 'brush' not in self.technique['acquired']:
            if (self.args.lift_pan_first or (not self.args.hard and self.args.layout_id==30)
                    or (self.args.hard and self.args.layout_id in (1,71))):
                self.lift_pan_before_brush_pickup(holder)
            try:
                brush = self.grasp_broom(required_arm=self.roles['brush_arm'])
            except RuntimeError as exc:
                if not str(exc).startswith('No cuRobo brush grasp:'):
                    raise
                self.clear_pan_for_brush(holder)
                brush = self.grasp_broom(required_arm=self.roles['brush_arm'])
            self.technique['acquired']['brush'] = self.step_count
        self.held = 'broom'
        return holder,brush

    def finish_interrupted_pan_retreat(self):
        pan = self.pose('broom_shovel')
        if not all(native.in_pan(pan,self.pose(name)) for name in native.CUBES):
            raise RuntimeError('Retreat recovery replay did not preserve all three swept blocks')
        holder = self.arms[self.roles['pan_arm']]
        fingers = holder.robot.get_joint_positions()[holder.grip]
        if min(fingers)<.032:
            raise RuntimeError('Retreat recovery requires the pan gripper to have released its handle')
        self.held = None
        self.result['stroke_preflight'] = deepcopy(self.args.physics_source['stroke_preflight'])
        self.finish_pan_retreat(holder)
        self.technique['released']['pan'] = self.step_count
        self.result['resumed_from'] = self.result['replay']
        self.result['replay'] = None

    def finish_interrupted_tool_return(self):
        holder,brush = self.pan_arm,self.brush_arm
        pan = self.pose('broom_shovel')
        contained = sum(native.in_pan(pan,self.pose(name)) for name in native.CUBES)
        required = 1 if self.args.resume_held_sweep else 3
        before_contact = self.args.compact_motion and self.args.physics_source.get('resume_with_tools_held')
        if self.args.resume_held_sweep and before_contact:
            required = 0
        if (holder is None or brush is None or self.held not in ('broom','broom_shovel')
                or contained<required
                or min(holder.robot.get_joint_positions()[holder.grip])<.0052
                or min(brush.robot.get_joint_positions()[brush.grip])<.0052):
            raise RuntimeError('Physical replay did not reconstruct the held tools and contained blocks')
        self.held = 'broom'
        initial = self.args.physics_source['initial_state']['objects']['broom']
        self.broom_pickup_pose = (np.asarray(initial['position']),Rotation.from_quat(
            np.roll(initial['quaternion_wxyz'],-1)).as_matrix())
        self.grips = [native.CLOSE,native.CLOSE]
        self.calibrate_brush_grip(brush)
        if self.args.resume_held_sweep:
            failed_parking = 'clear_brush_for_pan: tracking' in self.args.physics_source.get('error','')
            self.sweep_remaining(holder,brush,
                                 brush_parked=brush.phase=='clear_brush_for_pan' and not failed_parking)
        self.finish_tool_return(holder,brush)
        self.result['resumed_from'] = self.result['replay']
        self.result['replay'] = None

    def finish_tool_return(self, holder, brush):
        self.pan_arm=self.brush_arm=None
        self.release(brush)
        self.technique['released']['brush']=self.step_count
        self.unhold_pan(holder)
        self.technique['released']['pan']=self.step_count

    def assert_front_brush_contact(self):
        direction = self.technique['front_brush']
        if sum(direction['samples'].values())<2:
            raise native.SweepUnreachable('No measured movement on the leading bristle face')
        if max(direction['side_samples'].values())>=8:
            raise native.SweepUnreachable('Sustained brush-side contact moved a block laterally')

    def run(self):
        self.open_recording()
        if self.args.replay:
            self.replay_human_sweep()
            if self.args.resume_pan_retreat:
                self.finish_interrupted_pan_retreat()
            if self.args.resume_tool_return or self.args.resume_held_sweep:
                self.finish_interrupted_tool_return()
            if not self.technique['brushed_while_holding_pan']:
                raise RuntimeError('Replay did not reconstruct simultaneous tool use')
            self.assert_front_brush_contact()
            self.validate_success()
            self.technique['passed'] = True
            return
        self.wait(.45)
        holder,brush = self.acquire_tools()
        self.pan_arm,self.brush_arm=holder,brush
        self.sweep_remaining(holder,brush)
        self.assert_front_brush_contact()
        if not self.technique['brushed_while_holding_pan'] or self.technique['gripper_loss_samples']:
            raise RuntimeError('No continuous simultaneous tool-use evidence')
        self.finish_tool_return(holder,brush)
        self.validate_success()
        self.technique['passed']=True


if __name__=='__main__':
    native.Episode=HumanSweepEpisode
    raise SystemExit(native.main())
