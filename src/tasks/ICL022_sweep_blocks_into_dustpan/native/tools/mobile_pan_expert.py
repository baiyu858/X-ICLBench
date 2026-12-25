"""Use one arm to steady and bring the dustpan near each scattered block."""
from itertools import chain, islice, product

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import collect_episode as native
from build_scene import PAN_MOUTH_X, TABLE_Z
from shared_runtime.curobo_planning import quaternion
from steady_pan_expert import SteadyPanEpisode


class MobilePanEpisode(SteadyPanEpisode):
    screen_all_pan_candidates = False
    reviewed_pan_placements = ()
    proven_pan_placements = ()
    rejected_pan_trials = ()
    pan_targets_needing_full_preflight = ()
    shallow_pan_pushes = ()

    def sweep_end_depths(self, name, preferred):
        # At .034 m the bristle face still pushes the cube center inside
        # the pan's entry, while leaving the wrist farther from the holder.
        if name in self.shallow_pan_pushes:
            return .023,.034,preferred
        return preferred,.023,.034

    def pan_lift_targets(self, holder, pan_rotation):
        identity = np.eye(3)
        return ((.043*native.UP,identity),(.060*native.UP,identity))

    def sweep_lane(self,pan,cube):
        position,rotation = pan
        local = native.local_coordinates(pan,cube)
        limit = .028 if self.args.hard else .020
        lane = np.clip(local[1],-limit,limit)
        forward,lateral = rotation[:2,0],rotation[:2,1]
        center = position[:2]+lateral*lane
        return local,lane,forward,center,center+forward*local[0]

    def brush_reach_candidates(self, brush, name, cube, xy, heading, *, use_standalone_ik=True):
        # Reuse the native IK for geometric screening. An executed sweep still
        # needs a full cuRobo trajectory against the measured dual-arm scene.
        direction = np.array([np.cos(heading),np.sin(heading)])
        cross = np.array([-direction[1],direction[0]])
        planner = self.curobo_backend.planner
        config = self.configs[brush.index]
        mount = config['default_root_pos']+config['default_root_rot']
        current = self.joints(brush)
        if self.step_count!=getattr(self,'_brush_ik_step',None):
            self._brush_ik_step = self.step_count
            self._brush_ik_solutions = {}
        solutions = self._brush_ik_solutions
        cubes = [self.pose(name) for name in native.CUBES]
        candidate_pan = np.r_[xy,TABLE_Z+.0006],native.rot(heading+np.pi)
        current_pan = self.pose('broom_shovel')
        in_lane = [native.local_coordinates(current_pan,self.pose(name)[0]) for name in self.carried_cubes]
        if self.args.compact_motion:
            local,lane,forward,center,cube_start = self.sweep_lane(candidate_pan,cube)
            if not (PAN_MOUTH_X-.015<local[0]<.155 and abs(local[1])<.055):
                return
        else:
            lane = 0.
            forward = -direction
            center = xy+cross*np.clip((cube[:2]-xy)@cross,-.020,.020)
            cube_start = cube[:2]
        depth = .008 if any(abs(point[1]-lane)<.041 and point[0]<.005 for point in in_lane) else -.026
        runups = self.brush_runups(.036)
        bottoms = self.sweep_end_depths(name,depth)
        candidates = product(runups,self.brush_pitch_candidates,bottoms,self.brush_yaw_offsets)
        if self.args.compact_motion and not self.args.hard and self.args.layout_id==44:
            # Test different bristle pitches within the finite motion-planning budget.
            candidates = ((runup,tilt,end,degrees) for degrees,end,runup,tilt in
                          product(self.brush_yaw_offsets,bottoms,runups,self.brush_pitch_candidates))
        for runup,tilt,entry_depth,degrees in candidates:
            start = np.r_[cube_start+forward*runup,TABLE_Z+.0065]
            finish = np.r_[center+forward*entry_depth,TABLE_Z+.0065]
            yaw = heading+np.deg2rad(degrees)
            tip = self.stroke_tip(degrees)
            if self.seat_bristles_before_contact and not self.clear_brush_landing(start,yaw,tip,tilt,cubes):
                continue
            if not self.clear_pan_rim(np.linspace(start,finish,6),yaw,tip,tilt,pan=candidate_pan):
                continue
            if not self.clear_brush_flanks(np.linspace(start,finish,15),yaw,tip,tilt,cubes,name):
                continue
            if not use_standalone_ik:
                yield start,finish,yaw,tip,tilt,(degrees,runup,tilt,entry_depth)
                continue
            approach = start.copy()
            approach[2] = TABLE_Z+.045
            q = current
            for point in (approach,start,finish):
                position,orientation = self.brush_target(point,yaw,tip,tilt)
                pose = position.tolist()+quaternion(orientation)
                # Different tray distances share identical approach and
                # touchdown poses until the first physical movement.
                key = brush.index,tuple(pose),np.asarray(q).tobytes()
                if key not in solutions:
                    result = planner.solve_ik_to_joint(q,pose,mount)
                    solutions[key] = (np.asarray(result['joint_value']).copy()
                                      if result.get('status')=='Success' else None)
                q = solutions[key]
                if q is None:
                    break
            else:
                yield start,finish,yaw,tip,tilt,(degrees,runup,tilt,entry_depth)

    def brush_can_sweep_after_placement(self, brush, holder, joints, name, xy, heading, variants):
        candidate_pan = np.r_[xy,TABLE_Z+.0006],native.rot(heading+np.pi)
        with self.curobo_backend.predict_pan_placement(brush,holder,joints,candidate_pan):
            held = self.held
            self.held = 'broom'
            try:
                for option,(low,end,yaw,tip,tilt,configuration) in enumerate(islice(variants,8)):
                    high = low.copy()
                    high[2] = TABLE_Z+.045
                    q = self.joints(brush)
                    contact = f'contact:{name}'
                    stroke = np.linspace(low,end,int(np.ceil(np.linalg.norm(end-low)/.040))+1)[1:]
                    points = [(high,'approach_stroke'),(low,'lower_brush'),
                              *((point,contact) for point in stroke)]
                    try:
                        for point,phase in points:
                            position,orientation = self.brush_target(point,yaw,tip,tilt)
                            if phase=='approach_stroke':
                                path = self.plan_brush_approach(brush,q,position,orientation,option==0)
                            else:
                                path = self.curobo_backend.plan_pose(
                                    brush.index,q,position,orientation,phase,self.held)
                            self.check_motion_path(brush,phase,path)
                            q = path[-1]
                    except RuntimeError as exc:
                        if self.args.compact_motion and not self.args.hard and self.args.layout_id==44:
                            failures = self.result.setdefault('brush_stage_preflight_failures',[])
                            if len(failures)<30:
                                failures.append(dict(cube=name,phase=phase,reason=str(exc)[:170]))
                        continue
                    direction = end[:2]-low[:2]
                    direction /= np.linalg.norm(direction)
                    for retreat in self.brush_withdraw_points(end[:2],direction,.043):
                        position,orientation = self.brush_target(retreat,yaw,tip,tilt)
                        try:
                            self.curobo_backend.plan_pose(
                                brush.index,q,position,orientation,'withdraw_brush',self.held)
                        except RuntimeError:
                            continue
                        return configuration
            finally:
                self.held = held
        return None

    def human_pan_headings(self, name):
        return ()

    def offline_sweep_headings(self,name):
        return ()

    def verified_pan_path(self,holder,joints,target,orientation,phase):
        planner = self.curobo_backend
        path = planner.plan_pose(holder.index,joints,target,orientation,phase,self.held)
        try:
            self.check_motion_path(holder,phase,path)
        except native.SweepUnreachable as exc:
            reason = str(exc)
            unsafe_transfer = (phase=='reposition_pan' and
                               reason=='Carried dustpan trajectory crosses the table surface')
            if (not self.args.compact_motion or
                    not (unsafe_transfer or reason.startswith('Loaded dustpan trajectory tilts'))):
                raise
        else:
            return path

        # Keep the tray level through the transfer rather than allowing a
        # joint-space shortcut that tips the blocks out of the tray.
        position,rotation = holder.pose()
        pan,pan_r = self.pose('broom_shovel')
        in_grip = rotation.T@(pan-position)
        relative = rotation.T@pan_r
        measured = np.eye(4)
        measured[:3,3],measured[:3,:3] = position,rotation
        current = measured@np.linalg.inv(holder.kine.fk(self.joints(holder)))@holder.kine.fk(joints)
        start = current[:3,3]+current[:3,:3]@in_grip
        end = target+orientation@in_grip
        rotate = Slerp([0.,1.],Rotation.from_matrix([current[:3,:3]@relative,orientation@relative]))
        segments = []
        for fraction in (1/3,2/3,1.):
            wrist_r = rotate(fraction).as_matrix()@relative.T
            wrist = start+fraction*(end-start)-wrist_r@in_grip
            segment = planner.plan_pose(holder.index,joints,wrist,wrist_r,phase,self.held)
            self.check_motion_path(holder,phase,segment)
            segments.append(segment if not segments else segment[1:])
            joints = segment[-1]
        path = np.concatenate(segments)
        self.check_motion_path(holder,phase,path)
        return path

    def shifted_pan_descent(self,holder,brush,name,xy,heading):
        """Plan a nearby landing from the measured overhead pose before moving again."""
        grip,grip_r = holder.pose()
        pan,pan_r = self.pose('broom_shovel')
        in_grip = grip_r.T@(pan-grip)
        orientation = native.rot(heading+np.pi)@(grip_r.T@pan_r).T
        direction = np.array([np.cos(heading),np.sin(heading)])
        lateral = np.array([-direction[1],direction[0]])
        cube,_ = self.pose(name)
        joints = self.joints(holder)
        for forward,side in ((.008,0.),(.014,0.),(.020,0.),(.008,-.012),(.008,.012),
                             (.014,-.014),(.014,.014)):
            shifted = xy+direction*forward+lateral*side
            if abs(shifted[0])>=.43 or not -.27<shifted[1]<.195:
                continue
            target = np.r_[shifted,TABLE_Z+.0006]-orientation@in_grip
            try:
                path = self.verified_pan_path(holder,joints,target,orientation,'place_near_block')
                routes = self.brush_reach_candidates(brush,name,cube,shifted,heading)
                configuration = self.brush_can_sweep_after_placement(
                    brush,holder,path[-1],name,shifted,heading,routes)
            except RuntimeError:
                continue
            if configuration is not None:
                return shifted,target,orientation,path,configuration
        return None

    def close_pan_distance(self, holder, brush, name, preferred):
        # A failed dry run at unchanged joints and object poses is still
        # the same planning problem when the sweep loop comes back to it.
        adapted_layout = bool(self.args.hard and (self.result.get('layout_adjustment') or {}).get(
            'object_translations_m'))
        quick_staging = adapted_layout and not preferred
        failure_key = self.step_count,name,preferred and (
            adapted_layout or not self.screen_all_pan_candidates)
        failures = getattr(self,'_pan_position_failures',{})
        self._pan_position_failures = failures
        if failure_key in failures:
            raise native.SweepUnreachable(failures[failure_key])
        cube, _ = self.pose(name)
        pan_p, pan_r = self.pose('broom_shovel')
        cargo = [other for other in native.CUBES if native.in_pan((pan_p,pan_r),self.pose(other))]
        base = brush.kine.base[:2,3]
        nominal = np.arctan2(cube[1]-base[1],cube[0]-base[0])
        current_heading = np.arctan2(-pan_r[1,0],-pan_r[0,0])
        angles = [0.,.35,-.35,.70,-.70,1.05,-1.05,np.pi/2,-np.pi/2,
                  2.1,-2.1,2.6,-2.6,np.pi]
        if preferred:
            angles = angles[4:]+angles[:4]
        # Angles retained by successful cuRobo/PhysX sweeps in 045, 051
        # and the opposite hand setup in 008 keep the wrist branches usable.
        proven = (-.50,.19,.44) if brush.index==0 else (3.37,-2.91,2.70)
        headings = [nominal+angle for angle in angles]
        observed = self.human_pan_headings(name)
        headings = ([*observed,*proven,*headings] if preferred else
                    [*headings[:2],*observed,*proven,*headings[2:]])
        if cargo:
            headings = [current_heading+angle for angle in (0.,.26,-.26,.51,-.51)] + headings
        far_side = cube[0]*(1 if brush.index==0 else -1)
        if far_side > .10:
            # An outward stroke keeps the wrist behind a far-side block,
            # but its tray must fit inside the work area. Sample both
            # outward diagonals before trying a sweep back across the table.
            headings.extend(nominal+offset for offset in np.linspace(-1.35,1.35,13))
            headings.sort(key=lambda yaw:
                          1-np.cos(yaw-nominal)+
                          (.18 if cargo else 0.)*(1-np.cos(yaw-current_heading)))
        hard_short_staging = (self.args.hard and (name in self.pan_targets_needing_full_preflight
                              or name in getattr(self,'hard_early_preparation',())))
        if hard_short_staging:
            to_holder = holder.kine.base[:2,3]-cube[:2]
            holder_heading = np.arctan2(to_holder[1],to_holder[0])
            cardinal = (0.,np.pi,-np.pi/2,np.pi/2)
            headings = [*observed,*cardinal,holder_heading,
                        holder_heading-.24,holder_heading+.24,*headings]
        def heading_key(heading):
            if self.args.compact_motion:
                heading = (heading+np.pi)%(2*np.pi)-np.pi
            return round(heading,3)

        offline_headings = {heading_key(heading) for heading in self.offline_sweep_headings(name)}
        headings = [*sorted(offline_headings,key=lambda yaw:1-np.cos(yaw-nominal)),*headings]
        proven = {}
        proven_lanes = {}
        for target in self.proven_pan_placements:
            if target['cube']!=name:
                continue
            x,y,heading = target['requested']
            delta = np.array([x,y])-cube[:2]
            forward = np.array([np.cos(heading),np.sin(heading)])
            distance = float(delta@forward)
            lateral = float(delta@np.array([-forward[1],forward[0]]))
            if .068<distance<.155 and abs(lateral)<.025:
                key = heading_key(heading)
                proven.setdefault(key,[]).append(distance)
                proven_lanes.setdefault(key,[]).append((distance,lateral))
        headings = list(dict.fromkeys([*proven,*map(heading_key,headings)]))
        if quick_staging:
            headings = headings[:15]
        self.carried_cubes = tuple(cargo)
        tried = []
        used = self.result.setdefault('pan_follow',[])
        self.held = 'broom_shovel'
        joints = self.joints(holder)
        lift = None
        transfer = None
        transfer_checked = False
        if pan_p[2]<TABLE_Z+.030:
            # Screen the lift and complete placement before moving the pan.
            previous_lift = getattr(self,'failed_pan_lift',None)
            if previous_lift and previous_lift[0]==self.step_count:
                self.held = 'broom'
                self.carried_cubes = ()
                raise native.SweepUnreachable(f'Could not lift the dustpan clear for {name}: {previous_lift[1]}')
            link_p, link_r = holder.pose()
            for displacement,rotation in self.pan_lift_targets(holder,pan_r):
                target = pan_p+displacement+rotation@(link_p-pan_p)
                orientation = rotation@link_r
                try:
                    path = self.curobo_backend.plan_pose(
                        holder.index,joints,target,orientation,'raise_pan_above_blocks',self.held)
                    self.check_motion_path(holder,'raise_pan_above_blocks',path)
                except RuntimeError as exc:
                    tried.append(f'Dustpan lift candidate unavailable: {str(exc)[:140]}')
                else:
                    lift = ('raise_pan_above_blocks',target,orientation,path,.15)
                    joints = path[-1]
                    break
            else:
                self.held = 'broom'
                self.carried_cubes = ()
                self.failed_pan_lift = self.step_count,tried[-1:]
                raise native.SweepUnreachable(f'Could not lift the dustpan clear for {name}: {tried[-1:]}')
        for heading in headings:
            direction = np.array([np.cos(heading),np.sin(heading)])
            pan_rotation = native.rot(heading+np.pi)
            distances = (.069,.076,.089,.106,.128) if far_side>.22 else (.081,.103,.128)
            if hard_short_staging:
                distances = (.074,.080,.092,.106,.124)
            offsets = (0.,)
            if (self.args.hard and name in self.pan_targets_needing_full_preflight) or (
                    not self.args.hard and self.args.layout_id==30 and heading in offline_headings):
                offsets = (0.,-.016,.016)
            if quick_staging:
                distances = (.076,.095,.117)
                offsets = (0.,)
            cross = np.array([-direction[1],direction[0]])
            candidates = product((*proven.get(heading,()),*distances),offsets)
            if self.args.compact_motion:
                candidates = dict.fromkeys(chain(proven_lanes.get(heading,()),candidates))
            for distance,lateral in candidates:
                xy = cube[:2]+direction*distance+cross*lateral
                if any(previous['cube'] == name and
                       np.linalg.norm(np.asarray(previous['requested'][:2])-xy) < .018 and
                       abs(np.angle(np.exp(1j*(previous['requested'][2]-heading)))) < .28
                       for previous in used):
                    continue
                if any(previous['cube']==name and
                       np.linalg.norm(np.asarray(previous['requested'][:2])-xy)<.012 and
                       abs(np.angle(np.exp(1j*(previous['requested'][2]-heading))))<.18
                       for previous in self.reviewed_pan_placements):
                    continue
                if any(previous['cube']==name and
                       np.linalg.norm(np.asarray(previous['requested'][:2])-xy)<.008 and
                       abs(np.angle(np.exp(1j*(previous['requested'][2]-heading))))<.12
                       for previous in self.rejected_pan_trials):
                    continue
                # The fixed table extends beyond the default shared zone.
                # A far-side stroke can keep the tray on the holder's half.
                x_limit,y_limit = (.43,.195) if far_side>.22 else (.37,.175)
                if not (abs(xy[0]) < x_limit and -.27 < xy[1] < y_limit):
                    continue
                # Test the oriented pan footprint and handle against live free blocks.
                # Radial padding misses ramp/handle collisions and rejects valid side placements.
                actual_pan = self.pose('broom_shovel')
                if (actual_pan[0][2]<TABLE_Z-.025 or
                        min(holder.robot.get_joint_positions()[holder.grip])<.0052):
                    raise RuntimeError('Dustpan grip was lost while positioning the pan')
                neighbors = [(self.pose(other)[0][:2]-xy) @ pan_rotation[:2,:2]
                             for other in native.CUBES if other != name and
                             not native.in_pan(actual_pan,self.pose(other))]
                if any((-.080<x<.073 and abs(y)<.079) or (-.136<x<-.067 and abs(y)<.027)
                       for x,y in neighbors):
                    continue
                brush_routes = None
                check_with_motion_planner = heading in offline_headings
                if preferred or self.screen_all_pan_candidates:
                    reach = self.brush_reach_candidates(
                        brush,name,cube,xy,heading,use_standalone_ik=not check_with_motion_planner)
                    reachable = next(reach,None)
                    if reachable is None:
                        tried.append('official brush IK rejected the continuous stroke poses')
                        continue
                    brush_routes = chain((reachable,),reach)
                lp,lr = holder.pose()
                offset = lr.T@(actual_pan[0]-lp)
                relative_rotation = lr.T@actual_pan[1]
                wrist_r = pan_rotation @ relative_rotation.T
                wrist = np.r_[xy,TABLE_Z+.0006] - wrist_r @ offset
                floor_clearance = (self.args.compact_motion and not self.args.hard
                                   and self.args.layout_id==30)
                transit_height = .088 if floor_clearance else .046
                high = wrist+native.UP*transit_height
                try:
                    try:
                        approach = self.verified_pan_path(holder,joints,high,wrist_r,'reposition_pan')
                    except RuntimeError:
                        side = -1. if holder.index==0 else 1.
                        if side*pan_p[0]>=-.06:
                            raise
                        if not transfer_checked:
                            transfer_checked = True
                            way = lp+np.array([side*.105,-.032,.085])
                            try:
                                path = self.curobo_backend.plan_pose(
                                    holder.index,joints,way,lr,'reposition_pan',self.held)
                                self.check_motion_path(holder,'reposition_pan',path)
                            except RuntimeError:
                                pass
                            else:
                                transfer = path
                        if transfer is None:
                            raise
                        final_leg = self.curobo_backend.plan_pose(
                            holder.index,transfer[-1],high,wrist_r,'reposition_pan',self.held)
                        approach = np.concatenate([transfer,final_leg[1:]])
                    self.check_motion_path(holder,'reposition_pan',approach)
                    descent = self.verified_pan_path(holder,approach[-1],wrist,wrist_r,'place_near_block')
                except RuntimeError as exc:
                    tried.append(str(exc)[:260])
                    if isinstance(exc,native.SweepUnreachable):
                        rejections = self.result.setdefault('pan_payload_preflight_rejections',[])
                        if len(rejections)<30:
                            rejections.append(dict(cube=name,requested=[*xy,heading],reason=str(exc)))
                    if ((not self.args.hard and self.args.layout_id!=30) or
                            not str(exc).startswith('Carried dustpan path intersects loose')):
                        continue
                    high = wrist+native.UP*.088
                    try:
                        approach = self.curobo_backend.plan_pose(
                            holder.index,joints,high,wrist_r,'reposition_pan',self.held)
                        self.check_motion_path(holder,'reposition_pan',approach)
                        descent = self.curobo_backend.plan_pose(
                            holder.index,approach[-1],wrist,wrist_r,'place_near_block',self.held)
                        self.check_motion_path(holder,'place_near_block',descent)
                    except RuntimeError:
                        continue
                checked_brush_scene = brush_routes is not None and (
                    self.args.compact_motion or check_with_motion_planner
                    or name in self.pan_targets_needing_full_preflight)
                verified_configuration = None
                if checked_brush_scene:
                    verified_configuration = self.brush_can_sweep_after_placement(
                        brush,holder,descent[-1],name,xy,heading,brush_routes)
                    if verified_configuration is None:
                        tried.append('No full cuRobo stroke from the predicted opposite-arm pose')
                        continue
                try:
                    motions = ([] if lift is None else [lift]) + [
                        ('reposition_pan',high,wrist_r,approach,.078 if cargo else .10),
                        ('place_near_block',wrist,wrist_r,descent,.055),
                    ]
                    for phase,target,orientation,path,speed in motions:
                        aligned = np.max(np.abs(path[0]-self.joints(holder)))<=.030
                        if phase=='place_near_block':
                            grip_p,grip_r = holder.pose()
                            held_p,held_r = self.pose('broom_shovel')
                            measured_offset = grip_r.T@(held_p-grip_p)
                            measured_rotation = grip_r.T@held_r
                            offset_error = np.linalg.norm(measured_offset-offset)
                            angular_error = np.linalg.norm(measured_rotation-relative_rotation)
                            changed_grip = offset_error>.0015 or angular_error>.025
                            if self.args.compact_motion and changed_grip:
                                aligned = aligned and offset_error<=.007 and angular_error<=.080
                            if self.args.compact_motion and aligned and changed_grip:
                                try:
                                    self.check_motion_path(holder,phase,path)
                                except native.SweepUnreachable:
                                    aligned = False
                            if changed_grip and (not self.args.compact_motion or not aligned):
                                orientation = pan_rotation@measured_rotation.T
                                target = np.r_[xy,TABLE_Z+.0006]-orientation@measured_offset
                                aligned = False
                        before = self.step_count
                        try:
                            path_to_execute = path if aligned else None
                            if self.args.compact_motion and not aligned and phase!='raise_pan_above_blocks':
                                path_to_execute = self.verified_pan_path(
                                    holder,self.joints(holder),target,orientation,phase)
                            self.motion(holder,phase,target,orientation,speed,planned_path=path_to_execute)
                        except RuntimeError as exc:
                            if self.args.compact_motion and phase=='place_near_block' and self.step_count==before:
                                shifted = self.shifted_pan_descent(holder,brush,name,xy,heading)
                                if shifted is None:
                                    raise
                                xy,target,orientation,path,verified_configuration = shifted
                                self.motion(holder,phase,target,orientation,speed,planned_path=path)
                                continue
                            if (phase!='reposition_pan' or self.step_count!=before or lift is None):
                                raise
                            if not isinstance(exc,native.SweepUnreachable):
                                raise
                            current_point,current_rotation = holder.pose()
                            q = self.joints(holder)
                            overhead = current_point+native.UP*.050
                            takeoff = self.curobo_backend.plan_pose(
                                holder.index,q,overhead,current_rotation,phase,self.held)
                            transit = self.curobo_backend.plan_pose(
                                holder.index,takeoff[-1],target,orientation,phase,self.held)
                            path = np.concatenate([takeoff,transit[1:]])
                            self.check_motion_path(holder,phase,path)
                            self.motion(holder,phase,target,orientation,speed,planned_path=path)
                except RuntimeError as exc:
                    raise RuntimeError(f'Preplanned dustpan movement for {name} failed: {exc}') from exc
                self.wait(.12)
                measured_p,measured_r = self.pose('broom_shovel')
                placement_error = np.linalg.norm(measured_p[:2]-xy)
                if (self.args.compact_motion and placement_error <= .028
                        and TABLE_Z+.001 < measured_p[2] <= TABLE_Z+.030
                        and measured_r[2,2] >= .972
                        and (placement_error > .018 or measured_r[2,2] < .994
                             or measured_p[2] > TABLE_Z+.0032)):
                    grip_p,grip_r = holder.pose()
                    in_grip = grip_r.T@(measured_p-grip_p)
                    orientation = pan_rotation@(grip_r.T@measured_r).T
                    target = np.r_[xy,TABLE_Z+.0006]-orientation@in_grip
                    self.motion(holder,'place_near_block',target,orientation,.055)
                    self.wait(.12)
                    measured_p,measured_r = self.pose('broom_shovel')
                if (np.linalg.norm(measured_p[:2]-xy) > .018 or measured_r[2,2] < .994
                        or measured_p[2] > TABLE_Z+.0032):
                    self.result.setdefault('pan_placement_rejections',[]).append(dict(
                        cube=name, planned_xy=xy.tolist(), measured=measured_p.tolist(),
                        normal=float(measured_r[2,2]),step=self.step_count))
                    raise RuntimeError(f'Dustpan did not settle at its planned placement for {name}')
                used.append(
                    dict(cube=name,arm=holder.index,step=self.step_count,requested=[*xy,heading],
                         lane_offset_m=float((xy-cube[:2])@cross),
                         position=measured_p.tolist(),predicted_brush_configuration=verified_configuration))
                self.held = 'broom'
                self.carried_cubes = ()
                return
        self.held = 'broom'
        self.carried_cubes = ()
        message = f'No verified dustpan staging near {name}: {tried[-3:]}'
        failures[failure_key] = message
        raise native.SweepUnreachable(message)

    def continue_at_pan_lip(self, arm, name):
        pan = self.pose('broom_shovel')
        pan_p,pan_r = pan
        cube,_ = self.pose(name)
        local = native.local_coordinates(pan,cube)
        if not (.015 < local[0] < .085 and abs(local[1])<.049):
            return
        filled = [native.local_coordinates(pan,self.pose(other)[0])[:2]
                  for other in native.CUBES if other!=name and native.in_pan(pan,self.pose(other))]
        if not filled:
            return
        positions = [np.array([x,y]) for x in (-.022,.002) for y in (-.028,0.,.028)]
        positions.sort(key=lambda q:min(np.linalg.norm(q-p) for p in filled)
                       -.36*abs(q[1]-local[1]),reverse=True)
        pocket = next((q for q in positions if min(np.linalg.norm(q-p) for p in filled)>.027),None)
        if pocket is None:
            return
        end = pan_p[:2]+pan_r[:2,:2]@pocket
        self.stroke(arm,name,cube[:2],end,.0075,approach_height=.048)
        self.wait(.12)
        self.result.setdefault('pan_lip_followup',[]).append(dict(
            cube=name,step=self.step_count,target_local=pocket.tolist()))

    def sweep_current_block(self, arm, name):
        pan_pose = self.pose('broom_shovel')
        current, _ = self.pose(name)
        local,lane,forward,center,start = self.sweep_lane(pan_pose,current)
        if not (PAN_MOUTH_X-.015 < local[0] < .155 and abs(local[1]) < .055):
            raise native.SweepUnreachable('Block does not line up with the physically seated dustpan')
        other_inside = [native.local_coordinates(pan_pose,self.pose(other)[0])
                        for other in native.CUBES if other != name and native.in_pan(pan_pose,self.pose(other))]
        target_depth = -.026
        if any(abs(point[1]-lane)<.041 and point[0]<.005 for point in other_inside):
            target_depth = .008
        first,second,third = self.sweep_end_depths(name,target_depth)
        attempts = [(clearance,depth,None) for clearance,depth in (
            (.045,first),(.045,second),(.045,third),(.038,third),
            (.038,first),(.065,first),(.062,second))]
        latest = self.result['pan_follow'][-1] if self.result.get('pan_follow') else {}
        preferred = latest.get('predicted_brush_configuration')
        if preferred and latest['cube']==name and latest['step']==self.step_count:
            *configuration,depth = preferred
            attempts.insert(0,(.045,depth,tuple(configuration)))
        for index,(clearance,depth,configuration) in enumerate(attempts):
            target = center+forward*depth
            before = self.step_count
            try:
                self.stroke(arm,name,start,target,.0065,approach_height=clearance,
                            preferred_configuration=configuration)
            except native.SweepUnreachable as exc:
                safe_to_search = (self.args.hard and self.step_count==before and
                                  not isinstance(exc,native.PanReseatNeeded))
                if (index==len(attempts)-1 or
                        (not safe_to_search and not str(exc).startswith('No sweep route'))):
                    raise
            else:
                break
        self.wait(.10)
        self.result.setdefault('pan_stroke_checks',[]).append(dict(
            cube=name,step=self.step_count,
            cube_before_local=local.tolist(),
            cube_after_local=native.local_coordinates(
                self.pose('broom_shovel'),self.pose(name)[0]).tolist(),
            pan_position_after=self.pose('broom_shovel')[0].tolist()))
        if other_inside and not native.in_pan(self.pose('broom_shovel'),self.pose(name)):
            self.continue_at_pan_lip(arm,name)
        if not native.in_pan(self.pose('broom_shovel'),self.pose(name)):
            raise native.SweepUnreachable(f'Completed brush strokes did not seat {name} inside the pan')

    def pass_with_holders(self, holder, brush):
        remaining = [name for name in native.CUBES
                     if not native.in_pan(self.pose('broom_shovel'),self.pose(name))]
        base = brush.kine.base[:2,3]
        remaining.sort(key=lambda name: np.linalg.norm(self.pose(name)[0][:2]-base))
        for name in remaining:
            if native.in_pan(self.pose('broom_shovel'),self.pose(name)):
                continue
            for preferred in (False,True):
                try:
                    self.close_pan_distance(holder,brush,name,preferred)
                    self.sweep_current_block(brush,name)
                except native.SweepUnreachable:
                    continue
                else:
                    break

    def run(self):
        if self.args.replay:
            return native.Episode.run(self)
        self.open_recording()
        self.wait(.45)
        holder = self.hold_pan()
        brush = self.grasp_broom(required_arm=1-holder.index)
        self.pass_with_holders(holder,brush)
        if not all(native.in_pan(self.pose('broom_shovel'),self.pose(name)) for name in native.CUBES):
            self.unhold_pan(holder)
            self.release(brush,transfer=True)
            next_holder = self.hold_pan()
            brush = self.grasp_broom(required_arm=1-next_holder.index)
            holder = next_holder
            self.pass_with_holders(holder,brush)
        self.release(brush)
        self.unhold_pan(holder)
        self.validate_success()


if __name__ == '__main__':
    native.Episode = MobilePanEpisode
    raise SystemExit(native.main())
