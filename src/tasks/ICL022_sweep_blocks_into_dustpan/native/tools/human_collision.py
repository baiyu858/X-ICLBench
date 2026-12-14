"""Use oriented USD bounds for the opposite arm and dustpan surfaces."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

import collect_episode as native
from shared_runtime.curobo_planning import quaternion
from audit_arm_motion import winding


PAN_PARTS = ('Back','Bottom','EntryRamp','Handle','SideLeft','SideRight')


class HumanSweepBackend(native.SweepBackend):
    @contextmanager
    def predict_pan_placement(self, brush, holder, joints, candidate_pan):
        base = brush.kine.base
        into_base = np.linalg.inv(base)
        live_pan = np.eye(4)
        live_pan[:3,3],live_pan[:3,:3] = self.env.pose('broom_shovel')
        target_pan = np.eye(4)
        target_pan[:3,3],target_pan[:3,:3] = candidate_pan
        pan_delta = into_base @ target_pan @ np.linalg.inv(live_pan) @ base
        links = [np.eye(4)]
        now = self.env.joints(holder)
        current = predicted = holder.kine.base
        for origin,axis,q_now,q_next in zip(holder.kine.origins,holder.kine.axes,now,joints):
            start = np.eye(4)
            finish = np.eye(4)
            start[:3,:3] = Rotation.from_rotvec(axis*q_now).as_matrix()
            finish[:3,:3] = Rotation.from_rotvec(axis*q_next).as_matrix()
            current = current @ origin @ start
            predicted = predicted @ origin @ finish
            links.append(into_base @ predicted @ np.linalg.inv(current) @ base)
        self._predicted_pan = (brush.index,pan_delta,links)
        self._prediction_key = (pan_delta.tobytes(),*(link.tobytes() for link in links))
        self._live_scene_key = None
        try:
            yield
        finally:
            self._predicted_pan = None
            self._prediction_key = None
            self._live_scene_key = None

    def plan_pose(self,index,current,position,orientation,phase,carried=None):
        prediction = getattr(self,'_prediction_key',None)
        step = self.env.step_count
        if step!=getattr(self,'_failed_plan_step',None):
            self._failed_plan_step = step
            self._failed_plans = {}
            self._compact_routes = {}
            self._joint_fallbacks = {}
            self._kinematic_seeds = {}
        key = (prediction,self.geometry_key(index,carried,phase),phase,np.asarray(current).tobytes(),
               np.asarray(position).tobytes(),np.asarray(orientation).tobytes())
        previous = self._failed_plans.get(key)
        if previous is not None:
            raise RuntimeError(previous)
        cached = self._compact_routes.get(key)
        if cached is not None:
            self.refresh(index,carried,phase)
            return cached
        try:
            route = super().plan_pose(index,current,position,orientation,phase,carried)
            if self.env.args.compact_motion and winding(route):
                alternative = self.plan_pose_via_native_ik(index,current,position,orientation,phase,carried)
                if alternative is None or winding(alternative):
                    raise native.SweepUnreachable(f'{phase}: cuRobo route has avoidable joint winding')
                route = alternative
            if (self.env.args.layout_id==30 and carried and phase in (
                    'reposition_pan','place_near_block','approach_stroke')
                    and np.max(np.abs(route-route[0]))>3.20):
                alternative = self.plan_pose_via_native_ik(
                    index,current,position,orientation,phase,carried)
                if alternative is None or np.max(np.abs(alternative-alternative[0]))>3.20:
                    raise native.SweepUnreachable(f'{phase}: cuRobo tool route winds a joint by more than half a turn')
                route = alternative
            if self.env.args.compact_motion:
                self._compact_routes[key] = route
            return route
        except RuntimeError as exc:
            if 'cuRobo pose planning failed' not in str(exc):
                raise
            contact = phase.startswith('contact:')
            remaining = self._joint_fallbacks.get(phase,8 if contact else 16)
            if remaining and carried and (contact or phase in (
                    'approach_stroke','raise_pan_above_blocks','reposition_pan',
                    'place_near_block','preflight_pan_grasp_lift')):
                self._joint_fallbacks[phase] = remaining-1
                route = self.plan_pose_via_native_ik(index,current,position,orientation,phase,carried)
                if route is not None and (not self.env.args.compact_motion or not winding(route)):
                    if self.env.args.compact_motion:
                        self._compact_routes[key] = route
                    return route
            self._failed_plans[key] = str(exc)
            raise

    def plan_pose_via_native_ik(self,index,current,position,orientation,phase,carried):
        # The official planner can also connect a standalone IK solution
        # through its collision-aware joint trajectory optimizer.
        start = time.monotonic()
        config = self.env.configs[index]
        mount = config['default_root_pos']+config['default_root_rot']
        pose = np.asarray(position).tolist()+quaternion(orientation)
        solved = self.planner.solve_ik_to_joint(current,pose,mount)
        source = 'curobo_ik_and_joint'
        if solved.get('status')=='Success':
            goal = np.asarray(solved['joint_value'])
        else:
            remaining = self._kinematic_seeds.get(phase,3)
            if (not remaining or self.env.args.layout_id not in (6,12,30,54,61) or phase not in
                    ('approach_stroke','reposition_pan','place_near_block','raise_pan_above_blocks')):
                return None
            self._kinematic_seeds[phase] = remaining-1
            arm = self.env.arms[index]
            measured = np.eye(4)
            measured[:3,3],measured[:3,:3] = arm.pose()
            model_from_world = arm.kine.fk(self.env.joints(arm)) @ np.linalg.inv(measured)
            target = np.eye(4)
            target[:3,3],target[:3,:3] = position,orientation
            modeled_goal = model_from_world @ target
            try:
                goal = arm.kine.solve(modeled_goal[:3,3],modeled_goal[:3,:3],current)
            except RuntimeError:
                return None
            source = 'x5_ik_seed_curobo_joint'
        goal = self.env.arms[index].kine.nearest_equivalent(goal,current)
        return self.plan_carried_joint_goal(index,current,goal,phase,carried,pose,source,start)

    def plan_carried_joint_goal(self,index,current,goal,phase,carried,pose,source,start=None):
        if start is None:
            start = time.monotonic()
        self.refresh(index,carried,phase)
        result = self.planner.plan_joint(current,goal)
        scene = json.dumps(self.active_scene,sort_keys=True,separators=(',',':'))
        diagnostic = dict(arm=index,phase=phase,start_joints_rad=np.asarray(current).tolist(),
                          goal_pose_wxyz=pose,goal_joints_rad=goal.tolist(),carried_object=carried,
                          status=result.get('status'),elapsed_s=time.monotonic()-start,
                          diagnostics=result.get('diagnostics'),trajectory_source=source,
                          scene_sha256=hashlib.sha256(scene.encode()).hexdigest())
        with (self.env.args.output_dir/'curobo_planner_calls.jsonl').open('a') as stream:
            stream.write(json.dumps(diagnostic)+'\n')
        if result.get('status')!='Success':
            return None
        path = np.asarray(result['position'],float)
        if (path.ndim!=2 or path.shape[1]!=6 or not len(path) or not np.isfinite(path).all()
                or np.max(np.abs(path[0]-current))>.03 or np.max(np.abs(path[-1]-goal))>.03):
            return None
        with (self.env.args.output_dir/'curobo_nominal_paths.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(arm=index,phase=phase,positions_rad=path.tolist(),
                                         carried_object=carried,plan_type='joint'))+'\n')
        return path

    def exclude_obstacle(self,name,carried,phase):
        if carried=='broom_shovel' and name in self.env.carried_cubes:
            return True
        return super().exclude_obstacle(name,carried,phase)

    def initialize_motion_scene(self):
        session = self.env.session
        motion_planner = self.planner.motion_planner
        shape = tuple(sorted(self.scene(0,None).get('cuboid',{})))
        if (session is not None and getattr(session,'warmed_curobo',None) ==
                (id(motion_planner),shape)):
            self.refresh(0,None)
            self.env.result['planner_scene_initialization'] = dict(
                cuboid_count=len(shape),policy='reuse native allocation and refresh measured geometry',
                native_planner_parameters_preserved=True)
            return
        super().initialize_motion_scene()
        if session is not None:
            session.warmed_curobo = (id(self.planner.motion_planner),shape)

    def geometry_key(self,index,carried,phase):
        if phase in ('grasp_broom','retreat_after_release'):
            excluded = 'broom'
        elif phase=='grasp_pan':
            excluded = 'broom_shovel/Handle'
        elif phase in ('retreat_pan','retreat_steady_pan'):
            excluded = 'broom_shovel'
        elif phase and phase.startswith('contact:'):
            excluded = phase.split(':',1)[1]
        else:
            excluded = None
        cargo = self.env.carried_cubes if carried=='broom_shovel' else ()
        return self.env.step_count,index,carried,excluded,cargo

    def refresh(self,index,carried,phase=None):
        key = self.geometry_key(index,carried,phase)
        if key != getattr(self,'_live_scene_key',None):
            super().refresh(index,carried,phase)
            self._live_scene_key = key

    def scene(self,index,carried,phase=None):
        scene = self.measured_scene(index,carried,phase)
        prediction = getattr(self,'_predicted_pan',None)
        if prediction is None or index!=prediction[0]:
            return scene
        _,pan_delta,links = prediction
        scene = deepcopy(scene)
        proxies = self.env.result['native_collision_proxies'][str(index)]
        boxes = scene['cuboid']
        for key,proxy in proxies.items():
            name = proxy['object']
            if name=='broom_shovel':
                keys = [key,*(f'{key}_{part}' for part in PAN_PARTS[1:])]
                delta = pan_delta
            elif name in self.env.carried_cubes:
                keys,delta = (key,),pan_delta
            elif name.startswith('other_arm/'):
                link = name.rsplit('/',1)[-1]
                level = 0 if link=='base_link' else int(link[-1]) if link.startswith('link') else 6
                keys,delta = (key,),links[min(level,6)]
                # Leave a little room for joint tracking while the pan
                # settles at the predicted pose.
                boxes[key]['dims'] = [side+.004 for side in boxes[key]['dims']]
            else:
                continue
            for component in keys:
                if component not in boxes:
                    continue
                pose = boxes[component]['pose']
                if np.linalg.norm(pose[:3])>10.:
                    continue
                w,x,y,z = pose[3:]
                position = delta[:3,:3] @ pose[:3] + delta[:3,3]
                orientation = delta[:3,:3] @ Rotation.from_quat([x,y,z,w]).as_matrix()
                boxes[component]['pose'] = position.tolist()+quaternion(orientation)
        return scene

    def measured_scene(self,index,carried,phase=None):
        from pxr import Usd,UsdGeom

        key = self.geometry_key(index,carried,phase)
        if getattr(self,'_scene_cache_step',None)!=key[0]:
            self._scene_cache_step = key[0]
            self._scene_cache = {}
        if key in self._scene_cache:
            scene,proxies = self._scene_cache[key]
            self.env.result.setdefault('native_collision_proxies',{})[str(index)] = proxies
            return scene
        scene = super().scene(index,carried,phase)
        time = Usd.TimeCode.Default()
        cache = UsdGeom.BBoxCache(time,['default','render','proxy'])
        base = self.env.arms[index].kine.base
        boxes = scene['cuboid']
        proxies = self.env.result['native_collision_proxies'][str(index)]
        for key, proxy in list(proxies.items()):
            name = proxy['object']
            if name.startswith('other_arm/'):
                prim = self.stage.GetPrimAtPath(proxy['prim_path'])
                oriented = self.box_for(prim,base,cache,time)
                if oriented is not None:
                    boxes[key] = oriented
            if name == 'broom_shovel':
                pan = self.stage.GetPrimAtPath(proxy['prim_path'])
                parts = {prim.GetName():prim for prim in Usd.PrimRange(pan)
                         if prim.GetName() in PAN_PARTS and prim.IsA(UsdGeom.Gprim)}
                if set(parts)!=set(PAN_PARTS):
                    continue
                oriented = [self.box_for(parts[part],base,cache,time) for part in PAN_PARTS]
                if any(part is None for part in oriented):
                    continue
                excluded = self.exclude_obstacle(name,carried,phase)
                for number, (label,part) in enumerate(zip(PAN_PARTS,oriented)):
                    # The grasp may touch the handle, but the wrist must
                    # still reach it without crossing the dustpan tray.
                    if excluded and (phase!='grasp_pan' or label=='Handle'):
                        part['pose'][:3] = [100.,100.,100.]
                    component = key if number==0 else f'{key}_{label}'
                    boxes[component] = part
        self._scene_cache[key] = scene,proxies
        return scene

    @staticmethod
    def box_for(prim, base, cache, time):
        if not prim.IsValid():
            return None
        bound = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if bound.IsEmpty():
            return None
        low = np.asarray(bound.GetMin())
        high = np.asarray(bound.GetMax())
        from pxr import UsdGeom
        transform = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)).T
        axes = transform[:3,:3]
        scale = np.linalg.norm(axes,axis=0)
        if np.any(scale<=0.):
            return None
        orientation = axes/scale
        if (np.linalg.det(orientation)<.998 or
                np.max(np.abs(orientation.T@orientation-np.eye(3)))>.002):
            return None
        center = axes @ ((low+high)/2.) + transform[:3,3]
        rotation = base[:3,:3].T @ orientation
        position = base[:3,:3].T @ (center-base[:3,3])
        size = np.maximum((high-low)*scale,.0001)+.004
        return dict(dims=size.tolist(),pose=position.tolist()+quaternion(rotation))
