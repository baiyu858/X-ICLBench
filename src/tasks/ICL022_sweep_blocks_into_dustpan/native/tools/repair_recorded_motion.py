"""Re-execute accepted ICL022 controls with cuRobo paths for audited transit intervals."""
from collections import defaultdict
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from shared_runtime.curobo_planning import quaternion

import collect_episode as native
from audit_arm_motion import review_capture,review_physics,review_tcp,winding
from human_sweep_expert import HumanSweepEpisode


# The source holds the dustpan arm still over each of these intervals.
REPAIRS = {
    3395: (4137, 1, 'clear_brush_for_pan'),
    5932: (7676, 1, 'approach_stroke'),
    8313: (8821, 1, 'approach_stroke'),
    9394: (9958, 1, 'approach_stroke'),
    10615: (11850, 1, 'clear_brush_for_pan'),
    16375: (17125, 1, 'return_to_origin'),
}


def audited_transits(directory,source):
    if source.get('suite')=='hard' and source['layout_id']==74 and not source.get('arm_motion_protocol'):
        return REPAIRS
    repairs = {}
    dt = source['physics_dt_s']
    events = source['events']
    cached = directory/'repair_flags.json'
    if (directory/'joint.parquet').is_file():
        flags = review_capture(directory)+review_tcp(directory)
    elif cached.is_file():
        flags = json.loads(cached.read_text())
    else:
        flags = review_physics(directory)
    for flag in flags:
        arm = flag['arm']
        same_arm = [event for event in events if event['arm']==arm]
        phase = flag.get('phase','clear_brush_for_pan')
        index = min((i for i,event in enumerate(same_arm) if event['phase']==phase),
                    key=lambda i:abs(same_arm[i]['step']*dt-flag['at_s']))
        start = same_arm[index]['step']
        if abs(start*dt-flag['at_s'])>.050:
            raise RuntimeError('The motion flag could not be matched to a source phase')
        if flag['kind']=='park_then_approach_without_pan_move':
            index += 1
            phase = same_arm[index]['phase']
        end = same_arm[index+1]['step'] if index+1<len(same_arm) else source['steps']
        if start in repairs:
            end,arm,phase = max(repairs[start],(end,arm,phase))
        repairs[start] = end,arm,phase
    if not repairs or any(end>next_start for (start,(end,_,_)),next_start in
                          zip(sorted(repairs.items()),sorted(repairs)[1:])):
        raise RuntimeError('The audited bad transits must be separate from one another')
    return repairs


class RepairRecordedEpisode(HumanSweepEpisode):
    def __init__(self,args,app,layout,result,session=None):
        super().__init__(args,app,layout,result,session)
        if args.replay and not args.record:
            self.curobo_backend = self.backend_class(self)

    def motion_timing(self,phase,speed):
        translation,angular,rotation_time,minimum,settle = super().motion_timing(phase,speed)
        if phase=='approach_stroke' and self.held=='broom':
            # The recorded contact still uses the original grip transform.
            # Limit loaded wrist acceleration during the substituted approach.
            angular = min(angular,1.65)
            rotation_time = max(rotation_time,.6)
        return translation,angular,rotation_time,minimum,settle

    def replay_human_sweep(self):
        source = self.args.physics_source
        if self.args.record or not self.args.compact_motion:
            raise RuntimeError('Run the physical repair before the independent recording')
        technique = source['technique']
        if technique['source_roles']!=self.roles or not technique['passed']:
            raise RuntimeError('The repair requires the accepted human-matched source controls')
        if source.get('grasp'):
            self.result['grasp'] = deepcopy(source['grasp'])
        elif source.get('replay'):
            report = Path(source['replay'])/'result.json'
            if report.is_relative_to(native.ROOT) and report.is_file():
                measured = json.loads(report.read_text())
                if measured.get('source_id')==self.result['source_id'] and measured.get('grasp'):
                    self.result['grasp'] = measured['grasp']
        with native.open_replay_controls(self.args.replay) as stream:
            rows = [json.loads(line) for line in stream]
        repairs = audited_transits(self.args.replay,source)
        holder = self.arms[self.roles['pan_arm']]
        brush = self.arms[self.roles['brush_arm']]
        keys = [self.manager.process_name(arm.native_robot.arm_name) for arm in self.arms]
        grip_keys = [self.manager.process_name(arm.native_robot.gripper_name) for arm in self.arms]
        acquired = technique['acquired']
        released = technique['released']
        events = defaultdict(list)
        placements = defaultdict(list)
        for event in source['events']:
            events[event['step']].append(event)
        for placement in source['pan_follow']:
            placements[placement['step']].append(placement)
        self.result['pan_follow'] = []
        step_map = {0:0}
        offsets = np.zeros((2,6))
        old_step = 0
        while old_step < len(rows):
            step_map[old_step] = self.step_count
            if old_step==acquired['pan']:
                wrist,rotation = holder.pose()
                pan,_ = self.pose('broom_shovel')
                self.pan_link_offset = rotation.T@(pan-wrist)
            if old_step==max(acquired.values()):
                self.pan_arm,self.brush_arm = holder,brush
            if old_step==min(released.values()):
                self.pan_arm = self.brush_arm = None
            if old_step in repairs:
                stop,index,phase = repairs[old_step]
                arm = self.arms[index]
                key = keys[index]
                other_events = [event['step'] for event in source['events']
                                if event['arm']!=index and old_step<=event['step']<stop]
                if other_events:
                    handoff = min(other_events)
                    own_tail = np.asarray([row['control'][key]['position']
                                           for row in rows[handoff-1:stop]])
                    if handoff==old_step or np.max(np.ptp(own_tail,axis=0))>.030:
                        raise RuntimeError(f'The opposite arm is active inside the transit at {old_step}')
                    stop = handoff
                grippers = np.asarray([row['control'][grip_keys[index]]['position']
                                       for row in rows[old_step-1:stop]])
                if np.max(np.ptp(grippers,axis=0))>.0001:
                    raise RuntimeError(f'A gripper actuates inside the transit at {old_step}')
                opposite = keys[1-index]
                rests = np.asarray([row['control'][opposite]['position']
                                    for row in rows[old_step-1:stop]])
                if np.max(np.ptp(rests,axis=0))>.030:
                    raise RuntimeError(f'The opposite arm is moving inside the transit at {old_step}')
                before = self.step_count
                self.grips[index] = float(grippers[0,0])
                arm.target = next(event['target'] for event in events[old_step] if event['arm']==index)
                self.held = None
                for tool,label in (('brush','broom'),('pan','broom_shovel')):
                    if arm.target==label and acquired[tool]<=old_step<released[tool]:
                        self.held = label
                        break
                endpoints = [stop]
                if phase in ('steady_pan_approach','approach_broom'):
                    endpoints.extend(stop-steps for steps in (72,144,216) if stop-steps>old_step+25)
                last_error = RuntimeError(f'No usable endpoint for the transit at {old_step}')
                for end_point in endpoints:
                    suffix = [row['control'][key]['position'] for row in rows[end_point-1:stop]]
                    if winding(suffix):
                        continue
                    try:
                        next_repair = min((step for step, (_, other_arm, _) in repairs.items()
                                           if step>end_point and other_arm==index), default=len(rows))
                        continuation = np.asarray([row['control'][key]['position']
                                                   for row in rows[end_point-1:next_repair]])
                        offsets[index] = self.replan_transit(arm,suffix[0],phase,continuation)
                    except RuntimeError as exc:
                        if self.step_count!=before:
                            raise
                        last_error = exc
                    else:
                        stop = end_point
                        break
                else:
                    raise last_error
                duration = self.step_count-before
                for index in range(old_step,stop):
                    step_map[index] = before+round(duration*(index-old_step)/(stop-old_step))
                if old_step<=min(released.values())<stop:
                    self.pan_arm = self.brush_arm = None
                self.result.setdefault('replanned_transits',[]).append(dict(
                    source_start=old_step,source_end=stop,start=before,end=self.step_count,phase=phase))
                old_step = stop
                continue
            for event in events[old_step]:
                arm = self.arms[event['arm']]
                arm.phase,arm.target = event['phase'],event['target']
                self.result['events'].append({**event,'step':self.step_count})
            row = deepcopy(rows[old_step])
            for index,key in enumerate(keys):
                offset = offsets[index]
                row['control'][key]['position'] = (np.asarray(row['control'][key]['position'])+offset).tolist()
                row['joints'][index][:6] = (np.asarray(row['joints'][index][:6])+offset).tolist()
            self.step(row)
            old_step += 1
            for placement in placements[old_step]:
                position,_ = self.pose('broom_shovel')
                drift = np.linalg.norm(position-np.asarray(placement['position']))
                if drift>.020:
                    raise RuntimeError(f'Replayed dustpan placement drifted by {drift:.3f} m')
                self.result['pan_follow'].append(dict(placement,step=self.step_count,
                                                      replay_difference_m=float(drift)))
        step_map[old_step]=self.step_count
        self.result['stroke_preflight'] = [dict(item,step=step_map[item['step']])
                                           for item in source['stroke_preflight']]
        self.technique.update(acquired={name:step_map[value] for name,value in acquired.items()},
                              released={name:step_map[value] for name,value in released.items()},
                              swept=[dict(item,step=step_map[item['step']]) for item in technique['swept']])
        self.result['resumed_from']=self.result['replay']
        self.result['replay']=None

    def equivalent_transit_goals(self,arm,saved_goal,current,continuation):
        bounds = np.asarray(arm.kine.bounds)
        low = continuation.min(axis=0)
        high = continuation.max(axis=0)
        turns = [(-1,0,1) if hi-lo>2*np.pi else (0,) for lo,hi in bounds]
        goals = []
        for multiples in product(*turns):
            offset = 2*np.pi*np.asarray(multiples)
            goal = saved_goal+offset
            if (np.any(low+offset<bounds[:,0]-.001) or
                    np.any(high+offset>bounds[:,1]+.001) or winding([current,goal])):
                continue
            goals.append(goal)
        return sorted(goals,key=lambda goal:np.linalg.norm(goal-current))

    def replan_transit(self,arm,saved_goal,phase,continuation):
        current = self.joints(arm)
        position,orientation = arm.pose()
        actual = np.eye(4)
        actual[:3,3],actual[:3,:3] = position,orientation
        correction = actual@np.linalg.inv(arm.kine.fk(current))
        if phase=='return_to_origin':
            path = self.home_joint_path(arm,current)
            goals = [path[-1]]
        else:
            path = None
            goals = self.equivalent_transit_goals(arm,saved_goal,current,continuation)
        if self.held=='broom_shovel':
            pan = self.pose('broom_shovel')
            self.carried_cubes = tuple(name for name in native.CUBES if native.in_pan(pan,self.pose(name)))
        try:
            for goal in goals:
                desired = correction@arm.kine.fk(goal)
                pose = desired[:3,3].tolist()+quaternion(desired[:3,:3])
                planned = path if path is not None else self.curobo_backend.plan_carried_joint_goal(
                    arm.index,current,goal,phase,self.held,pose,'repaired_recorded_transit')
                try:
                    if planned is not None:
                        self.check_motion_path(arm,phase,planned)
                except RuntimeError:
                    planned = None
                if planned is None:
                    try:
                        planned = self.replan_via_clearance(
                            arm,current,goal,phase,position,orientation,desired,pose)
                    except RuntimeError:
                        continue
                self.motion(arm,phase,desired[:3,3],desired[:3,:3],.23,planned_path=planned)
                return np.rint((goal-np.asarray(saved_goal))/(2*np.pi))*2*np.pi
            raise RuntimeError(f'cuRobo rejected the short {phase} path')
        finally:
            self.carried_cubes = ()

    def replan_via_clearance(self,arm,current,goal,phase,position,orientation,desired,pose):
        planner = self.curobo_backend
        side = 2*arm.index-1
        finish = desired[:3,3]
        waypoints = [(finish+native.UP*.060,desired[:3,:3]),
                     (position+native.UP*.085,orientation),
                     (position+np.array([side*.070,-.035,.085]),orientation)]
        if phase in ('steady_pan_approach','approach_broom','approach_stroke'):
            interpolate = Slerp((0.,1.),Rotation.from_matrix([orientation,desired[:3,:3]]))
            for fraction in (.45,.7):
                midpoint = (1-fraction)*position+fraction*finish
                rotation = interpolate(fraction).as_matrix()
                waypoints.extend((midpoint+np.array(delta),rotation) for delta in
                                 ((0.,0.,.105),(side*.095,0.,.095),
                                  (0.,.090,.090),(0.,-.090,.095),(0.,0.,.180)))
        for point,rotation in waypoints:
            try:
                first = planner.plan_pose(arm.index,current,point,rotation,phase,self.held)
                last = planner.plan_carried_joint_goal(
                    arm.index,first[-1],goal,phase,self.held,pose,'repaired_recorded_transit')
                if last is not None:
                    joined = np.concatenate([first,last[1:]])
                    self.check_motion_path(arm,phase,joined)
                    return joined
            except RuntimeError:
                continue
        raise RuntimeError(f'cuRobo rejected the short {phase} path')


if __name__=='__main__':
    native.Episode=RepairRecordedEpisode
    raise SystemExit(native.main())
