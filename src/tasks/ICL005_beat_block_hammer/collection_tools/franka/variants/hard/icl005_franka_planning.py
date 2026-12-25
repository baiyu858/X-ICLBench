"""Task-local Panda geometry, distance-first strategy selection and straight paths.

Hardware is read from the canonical Franka bundle; object layouts are never edited.
Endpoint screening is complemented by the native planner during execution.
"""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def quaternion(r):
    return np.roll(Rotation.from_matrix(r).as_quat(), 1).tolist()


def transform(p, r):
    t = np.eye(4); t[:3, :3] = r; t[:3, 3] = p
    return t


def skew(a):
    x, y, z = a
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


class Panda:
    def __init__(self, urdf, bases, collision_config):
        root = ET.parse(urdf).getroot()
        self.bases = bases
        self.joints = []
        self.lo, self.hi, self.velocity_limits = [], [], []
        for j in root.findall('joint'):
            o = j.find('origin'); a = j.find('axis')
            xyz = np.fromstring(o.get('xyz', '0 0 0'), sep=' ') if o is not None else np.zeros(3)
            rpy = np.fromstring(o.get('rpy', '0 0 0'), sep=' ') if o is not None else np.zeros(3)
            axis = np.fromstring(a.get('xyz', '1 0 0'), sep=' ') if a is not None else np.array([1., 0., 0.])
            name = j.get('name'); kind = j.get('type')
            self.joints.append((name, j.find('parent').get('link'), j.find('child').get('link'),
                                transform(xyz, Rotation.from_euler('xyz', rpy).as_matrix()), kind, axis))
            if kind == 'revolute':
                limit = j.find('limit'); self.lo.append(float(limit.get('lower'))); self.hi.append(float(limit.get('upper')))
                self.velocity_limits.append(float(limit.get('velocity')))
        self.lo, self.hi = np.array(self.lo), np.array(self.hi)
        self.velocity_limits = np.minimum(1.9, .90*np.asarray(self.velocity_limits))
        cspace=collision_config.get('cspace',{})
        self.acceleration_limits=.8*np.broadcast_to(cspace.get('max_acceleration',15.),(7,)).copy()
        self.jerk_limits=.8*np.broadcast_to(cspace.get('max_jerk',500.),(7,)).copy()
        self.sphere_config = collision_config['collision_spheres']
        self.ignore = {frozenset((a, b)) for a, bs in collision_config['self_collision_ignore'].items() for b in bs}
        self.buffers = collision_config.get('self_collision_buffer', {})
        self.chain = []
        pending = 'panda_hand'
        by_child = {j[2]: j for j in self.joints}
        while pending in by_child:
            j = by_child[pending]; self.chain.append(j); pending = j[1]
        self.chain.reverse()

    def fk(self, q, side, jacobian=False):
        b = self.bases[side]
        t = transform(b['base_pos'], rotation(b['base_quat_wxyz']))
        axes, origins = [], []
        k = 0
        for _, _, _, origin, kind, axis in self.chain:
            t = t @ origin
            if kind == 'revolute':
                axes.append(t[:3, :3] @ axis); origins.append(t[:3, 3].copy())
                t = t @ transform([0., 0., 0.], Rotation.from_rotvec(axis*q[k]).as_matrix()); k += 1
        return (t, np.array(axes), np.array(origins)) if jacobian else t

    def transforms(self, q, side, grip=.04):
        b = self.bases[side]
        ts = {'panda_link0': transform(b['base_pos'], rotation(b['base_quat_wxyz']))}
        qs = {f'panda_joint{i+1}': float(v) for i, v in enumerate(q)}
        qs.update(panda_finger_joint1=grip, panda_finger_joint2=grip)
        pending = self.joints.copy()
        while pending:
            remaining = []
            for name, parent, child, origin, kind, axis in pending:
                if parent not in ts:
                    remaining.append((name, parent, child, origin, kind, axis)); continue
                t = ts[parent] @ origin; value = qs.get(name, 0.)
                if kind == 'revolute': t = t @ transform([0., 0., 0.], Rotation.from_rotvec(axis*value).as_matrix())
                elif kind == 'prismatic': t = t @ transform(axis*value, np.eye(3))
                ts[child] = t
            if len(remaining) == len(pending): raise ValueError('Unresolved Panda URDF tree')
            pending = remaining
        return ts

    def spheres(self, q, side, grip=.04):
        ts = self.transforms(q, side, grip); centers, radii, links = [], [], []
        for link, balls in self.sphere_config.items():
            if link not in ts: continue
            for ball in balls:
                if ball['radius'] <= 0: continue
                centers.append(ts[link][:3, 3] + ts[link][:3, :3] @ ball['center'])
                radii.append(ball['radius']); links.append(link)
        return np.array(centers), np.array(radii), links

    def external_gap(self, q, side, grip=.04):
        other = 'right' if side == 'left' else 'left'
        a, ar, _ = self.spheres(q, side, grip)
        b, br, _ = self.spheres(self.bases[other]['initial_joint_pos'], other)
        return float((np.linalg.norm(a[:, None, :]-b[None, :, :], axis=2)-ar[:, None]-br[None, :]).min())

    def ik(self, position, orientation, side, seed, *, trials=6, require_external=True,continuity=False):
        p, r = np.asarray(position), np.asarray(orientation)
        reference=np.asarray(seed);weight=.01 if continuity else 0.
        def fun(q):
            t = self.fk(q, side)
            residual=np.r_[t[:3, 3]-p, .2*(t[:3, :3]-r).ravel()]
            return np.r_[residual,weight*(q-reference)] if continuity else residual
        def jac(q):
            t, axes, origins = self.fk(q, side, True)
            base=np.array([np.r_[np.cross(a, t[:3, 3]-o), .2*(skew(a)@t[:3, :3]).ravel()]
                             for a, o in zip(axes, origins)]).T
            return np.vstack([base,weight*np.eye(7)]) if continuity else base
        rng = np.random.default_rng(5912)
        seeds = [seed, self.bases[side]['initial_joint_pos'], (self.lo+self.hi)/2]
        best = None
        for i in range(trials):
            q = seeds[i] if i < len(seeds) else rng.uniform(self.lo, self.hi)
            solved = least_squares(fun, np.clip(q, self.lo+1e-7, self.hi-1e-7), jac=jac,
                                   bounds=(self.lo, self.hi), max_nfev=200 if continuity else 140, ftol=1e-11 if continuity else 1e-9, xtol=1e-11 if continuity else 1e-9, gtol=1e-11 if continuity else 1e-9)
            t = self.fk(solved.x, side); pe = float(np.linalg.norm(t[:3, 3]-p))
            re = float(Rotation.from_matrix(r.T@t[:3, :3]).magnitude())
            gap = self.external_gap(solved.x, side) if pe < .003 and re < .03 and require_external else None
            ok = pe < .003 and re < .03 and (not require_external or gap is not None and gap >= .005)
            item = dict(success=bool(ok), q=solved.x.tolist(), position_error_m=pe,
                        rotation_error_rad=re, other_arm_gap_m=gap, cost=float(np.linalg.norm(fun(solved.x))))
            if best is None or item['cost'] < best['cost']: best = item
            if ok: return item
        return best

    def assert_path_clear(self, positions, side, grip, table_z):
        """Validate dense straight-path samples against self, table and other arm."""
        for frame, q in enumerate(positions):
            if np.any(q < self.lo-1e-6) or np.any(q > self.hi+1e-6): raise RuntimeError('Cartesian line exceeds joint limits')
            c, rad, links = self.spheres(q, side, grip)
            gap = self.external_gap(q, side, grip)
            if gap < .006: raise RuntimeError(f'Cartesian line approaches other arm: {gap:.4f} m at sample {frame}')
            for i, a in enumerate(links):
                if a not in ('panda_link0', 'panda_link1') and c[i, 2]-rad[i] < table_z-.001:
                    raise RuntimeError(f'Cartesian line intersects table: {a}')
                for j in range(i+1, len(links)):
                    b = links[j]
                    if a == b or frozenset((a, b)) in self.ignore: continue
                    clearance = np.linalg.norm(c[i]-c[j])-rad[i]-rad[j]
                    if clearance < -.001:
                        raise RuntimeError(f'Cartesian line self collision: {a}/{b} sample {frame}')
            relative=getattr(self,'held_relative',None)
            if relative is not None:
                from icl005_manipulation_geometry import hammer_collision_vertices
                rp,rr=relative;t=self.fk(q,side);hp=t[:3,3]+t[:3,:3]@rp;hr=t[:3,:3]@rr
                tool=hammer_spheres();centers=tool[:,:3]@hr.T+hp
                other='right' if side=='left' else 'left'
                oc,orr,_=self.spheres(self.bases[other]['initial_joint_pos'],other)
                other_gap=np.linalg.norm(centers[:,None,:]-oc[None,:,:],axis=2)-tool[:,3,None]-orr[None,:]
                if other_gap.min()<.006:raise RuntimeError('Held hammer approaches inactive arm on Cartesian line')
                for i,link in enumerate(links):
                    if frozenset(('attached_object',link)) in self.ignore:continue
                    gap=np.linalg.norm(centers-c[i],axis=1)-tool[:,3]-rad[i]
                    if gap.min()<-.001:raise RuntimeError('Held hammer self collision with '+link)
                bottom=float((hammer_collision_vertices()@hr.T+hp)[:,2].min())
                # PhysX-supported initial meshes may penetrate by fractions of
                # a millimetre. Permit that existing contact during lift-off,
                # but never descend further into the table.
                initial_bottom=getattr(self,'support_contact_bottom',table_z)
                if bottom<min(table_z-.0005,initial_bottom-.0001):
                    raise RuntimeError('Held hammer intersects table on Cartesian line')


def top_grasp(hp, hr, tcp, flip=False):
    from icl005_manipulation_geometry import GRASP_LOCAL_M
    down = np.array([0., 0., -1.]); closing = np.cross(down, hr[:, 1]); closing /= np.linalg.norm(closing)
    if flip: closing = -closing
    er = np.column_stack((np.cross(closing, down), closing, down))
    gp = np.asarray(hp)+hr@GRASP_LOCAL_M
    return gp, er, gp-er@np.array([0., 0., tcp])


def strategy_targets(hp, hr, bp, br, tcp, heading, flip, table_z):
    from icl005_manipulation_geometry import hammer_rotation_for_heading, hammer_collision_vertices
    from icl005_strike_contract import FACE_CENTER, BLOCK_HALF_HEIGHT
    gp, er, hand = top_grasp(hp, hr, tcp, flip)
    rp, rr = er.T@(hp-hand), er.T@hr
    strike = hammer_rotation_for_heading(heading)
    def held(center, rot):
        wrist = rot@rr.T
        return center-wrist@rp, wrist
    surface = bp+br[:, 2]*BLOCK_HALF_HEIGHT
    center = surface+br[:, 2]*.10-strike@FACE_CENTER
    place = np.asarray(hp).copy()
    place[2] = table_z-float((hammer_collision_vertices()@hr.T)[:, 2].min())+.003
    return [('approach', hand+[0., 0., .12], er), ('grasp', hand, er),
            ('lift', *held(hp+[0., 0., .18], hr)), ('reorient', *held(hp+[0., 0., .18], strike)),
            ('approach_block', *held(center, strike)),
            ('strike', *held(surface-br[:, 2]*.0015-strike@FACE_CENTER, strike)),
            ('retreat_block', *held(center, strike)), ('carry_return', *held(place+[0., 0., .18], strike)),
            ('reorient_return', *held(place+[0., 0., .18], hr)), ('place', *held(place, hr))]


def select_strategy(model, objects, robot, table_z,approach_height=.12):
    hp = np.asarray(objects['hammer']['default_pos'], float); hr = rotation(objects['hammer']['default_ori'])
    bp = np.asarray(objects['block']['default_pos'], float); br = rotation(objects['block']['default_ori'])
    ranked = sorted(robot['arms'], key=lambda s: np.linalg.norm(hp[:2]-robot['arms'][s]['base_pos'][:2]))
    audits = []
    for side in ranked:
        for flip in (False, True):
            for heading in (90., 0., 180., 270.):
                q = np.asarray(robot['arms'][side]['initial_joint_pos']); checks=[]
                for phase, pos, rot in strategy_targets(hp, hr, bp, br, robot['tcp_offset_m'], heading, flip, table_z):
                    if phase=='approach':pos=np.asarray(pos)+[0,0,approach_height-.12]
                    result = model.ik(pos, rot, side, q, trials=5)
                    checks.append(dict(phase=phase, **{k:v for k,v in result.items() if k!='q'}))
                    if not result['success']: break
                    q = np.array(result['q'])
                audit = dict(side=side, heading_deg=heading, grasp_flip=flip, checks=checks,
                             hammer_distance_m=float(np.linalg.norm(hp[:2]-robot['arms'][side]['base_pos'][:2])))
                audits.append(audit)
                if len(checks)==10 and all(c['success'] for c in checks):
                    return dict(side=side, heading_deg=heading, grasp_flip=flip, distance_order=ranked,approach_height_m=approach_height,
                                policy='nearest_pickup_arm_with_full_sequence_endpoint_screen', candidates=audits)
    raise RuntimeError('No arm/heading has all task endpoint poses reachable with other-arm clearance: '+str(audits))


def inactive_arm_scene(model, side, base_scene, margin=.010):
    import copy
    scene=copy.deepcopy(base_scene); other='right' if side=='left' else 'left'
    c, rad, links=model.spheres(model.bases[other]['initial_joint_pos'],other)
    base=model.bases[side]; r=rotation(base['base_quat_wxyz']); c=(c-np.array(base['base_pos']))@r
    scene['sphere']={f'inactive_{other}_{i:03d}':dict(radius=float(v+margin),pose=point.tolist()+[1.,0.,0.,0.])
                     for i,(point,v) in enumerate(zip(c,rad))}
    return scene


def straight_path(model, side, current, goal, fps, grip, table_z):
    """Continuous Cartesian IK with velocity/acceleration/jerk-aware timing."""
    start=model.fk(current,side); end=np.array(goal[:3]); er=rotation(goal[3:])
    angle=float(Rotation.from_matrix(er.T@start[:3,:3]).magnitude())
    xy=float(np.linalg.norm(end[:2]-start[:2,3]))
    if xy>.050 or angle>.105: raise RuntimeError(f'Vertical path is not aligned: xy={xy:.4f} angle={angle:.4f}')
    distance=np.linalg.norm(end-start[:3,3]); count=max(24,int(np.ceil(distance/.001)))
    points=[]; q=np.array(current)
    for f in np.linspace(0.,1.,count+1):
        pos=start[:3,3]*(1-f)+end*f
        solved=model.ik(pos,er,side,q,trials=1,continuity=True)
        if not solved['success']: raise RuntimeError('Continuous Cartesian IK failed: '+str(solved))
        q=np.array(solved['q']); points.append(q)
    points=np.array(points)
    spline=CubicSpline(np.linspace(0.,1.,len(points)),points,axis=0,bc_type='natural')
    dense=spline(np.linspace(0.,1.,max(500,len(points)*5)))
    if np.any(dense<model.lo-1e-7) or np.any(dense>model.hi+1e-7):
        # Preserve the bounded IK samples near a joint stop. Natural cubic
        # interpolation overshot the valid elbow limit by 2.2 microradians.
        # PCHIP stays inside the adjacent samples; all dynamics and collision
        # checks below still apply to the resampled path.
        spline=PchipInterpolator(np.linspace(0.,1.,len(points)),points,axis=0)
    duration=max(.25,1.875*distance/.35,1.875*float((np.abs(np.diff(points,axis=0)).sum(axis=0)/model.velocity_limits).max()))
    for _ in range(8):
        ticks=np.linspace(0.,1.,max(4,int(np.ceil(duration*fps)))+1)
        fraction=10*ticks**3-15*ticks**4+6*ticks**5
        result=spline(fraction)
        metrics=vertical_path_metrics(model,result,fps)
        factor=max(metrics['velocity_ratio'],metrics['acceleration_ratio']**.5,metrics['jerk_ratio']**(1/3))
        if factor<=1.0001:break
        duration=(len(result)-1)/fps*max(1.02,factor*1.015)
    else:raise RuntimeError('Cannot time Cartesian path within joint dynamic limits')
    poses=np.array([model.fk(q,side) for q in result])
    lateral=np.linalg.norm(poses[:,:2,3]-end[:2],axis=1)
    orientation=np.array([Rotation.from_matrix(er.T@p[:3,:3]).magnitude() for p in poses])
    if lateral.max()>.050 or orientation.max()>.105:
        raise RuntimeError(f'Resampled Cartesian path deviates: lateral_max_m={lateral.max():.6f} limit_m=0.050 orientation_max_rad={orientation.max():.6f} limit_rad=0.105')
    model.assert_path_clear(result,side,grip,table_z)
    return result


def vertical_path_metrics(model,positions,fps):
    positions=np.asarray(positions);v=np.diff(positions,axis=0)*fps
    a=np.diff(v,axis=0)*fps;j=np.diff(a,axis=0)*fps
    return dict(duration_s=(len(positions)-1)/fps,
        velocity_ratio=float((np.abs(v)/model.velocity_limits).max(initial=0)),
        acceleration_ratio=float((np.abs(a)/model.acceleration_limits).max(initial=0)),
        jerk_ratio=float((np.abs(j)/model.jerk_limits).max(initial=0)))


def vertical_postures(model,side,current,goal,fps,grip,table_z,*,max_candidates=1):
    """Find smooth descent branches before approaching the contact region."""
    start=model.fk(current,side);top=np.r_[np.asarray(goal[:2]),start[2,3]].tolist()+list(goal[3:])
    orientation=rotation(goal[3:]);rng=np.random.default_rng(7818)
    seeds=[model.bases[side]['initial_joint_pos'],current,(model.lo+model.hi)/2]
    seeds += [rng.uniform(model.lo+.01,model.hi-.01) for _ in range(35)]
    candidates=[];tops=[]
    ideal=max(.5,1.875*float(np.linalg.norm(np.asarray(top[:3])-goal[:3]))/.25)
    for seed in seeds:
        solved=model.ik(top[:3],orientation,side,seed,trials=1)
        if not solved['success']:continue
        top_joint=np.asarray(solved['q'])
        if any(np.linalg.norm(top_joint-old)<.3 for old in tops):continue
        tops.append(top_joint)
        try:
            down=straight_path(model,side,top_joint,goal,fps,grip,table_z)
        except RuntimeError:continue
        metrics=vertical_path_metrics(model,down,fps)
        candidates.append(dict(top_joint=top_joint,metrics=metrics))
        if len(candidates)>=max_candidates and metrics['duration_s']<=ideal+.5:break
    return sorted(candidates,key=lambda c:c['metrics']['duration_s'])


@lru_cache(maxsize=1)
def hammer_spheres():
    """Inscribed collision-hull spheres; preserves authored support planes."""
    from scipy.spatial import ConvexHull
    from icl005_manipulation_geometry import hammer_collision_vertices
    verts=hammer_collision_vertices(); hull=ConvexHull(verts); low,high=verts.min(0),verts.max(0)
    axes=[np.linspace(a+.004,b-.004,max(2,int(np.ceil((b-a)/.009)))) for a,b in zip(low,high)]
    grid=np.array(np.meshgrid(*axes,indexing='ij')).reshape(3,-1).T
    distances=-(grid@hull.equations[:,:3].T+hull.equations[:,3]).max(axis=1)
    good=distances>.003; grid=grid[good]; radii=distances[good]-.0005
    selected=[]; uncovered=np.ones(len(grid),bool)
    while uncovered.any() and len(selected)<128:
        scores=np.where(uncovered,radii,-1.)
        i=int(scores.argmax()); selected.append(i)
        uncovered[np.linalg.norm(grid-grid[i],axis=1)<radii[i]*.9]=False
    return np.c_[grid[selected],radii[selected]]
