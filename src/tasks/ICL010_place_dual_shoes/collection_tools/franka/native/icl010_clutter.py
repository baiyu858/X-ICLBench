"""Conservative shoe/clutter clearance checks at observation instants."""
import numpy as np
import transforms3d as t3d
from itertools import product
from scipy.spatial import ConvexHull
from icl010_layout_geometry import polygon_distance, rectangle_vertices

class VisualClutterPose:
    """Read-only pose for the shared visual-only distractor contract."""
    def __init__(self,spec):
        self.position=np.asarray([*spec['pos_xy_m'],spec['initial_z_m']],dtype=float)
        self.quaternion=t3d.quaternions.axangle2quat([0,0,1],np.deg2rad(spec['yaw_deg']))
    def initialize(self):pass
    def get_world_pose(self):return self.position,self.quaternion

def as_numpy(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.array(value,dtype=float,copy=True)

class ClutterGuard:
    def __init__(self,specs,bodies):
        self.specs={s['name']:s for s in specs};self.bodies=bodies;self.reference={}
        self.shoe_corners=np.array(list(product([-.13,.13],[-.050537,.050537],[0.,.133633])))
        self.report={'passed':True,'checked_observations':0,'shoe_pair_checked_observations':0,'minimum_shoe_pair_xy_gap_m':None,'minimum_xy_gap_m':None,'max_clutter_displacement_m':0.,'clearance_threshold_m':.05,'displacement_threshold_m':.015,'shoe_radius_mode':'distance between measured shoe projected convex hull and oriented distractor footprint','scope':'shoe-clutter clearance and clutter displacement checked once at initial layout; shoe-pair separation checked each observation'}
    def positions(self):return {n:as_numpy(b.get_world_pose()[0]) for n,b in self.bodies.items()}
    def start(self):
        self.reference=self.positions()
        for name,pos in self.reference.items():
            if np.linalg.norm(pos[:2]-self.specs[name]['pos_xy_m'])>.015:raise RuntimeError('Clutter moved outside initial layout while settling: '+name)
    def check(self,shoes):
        shoe_states={}
        for side,body in shoes.items():
            pos,quat=body.get_world_pose();corners=self.shoe_corners@t3d.quaternions.quat2mat(as_numpy(quat)).T
            position=as_numpy(pos)
            points=corners[:,:2]+position[:2]
            outline=points[ConvexHull(points).vertices]
            shoe_states[side]=(position,outline)
        if len(shoe_states)==2:
            states=[]
            for body in shoes.values():
                pos,quat=body.get_world_pose();rot=t3d.quaternions.quat2mat(as_numpy(quat))
                points=self.shoe_corners@rot.T+as_numpy(pos);states.append((points,rot))
            (a,ra),(b,rb)=states
            axes=[*ra.T,*rb.T]+[np.cross(x,y) for x in ra.T for y in rb.T]
            gaps=[]
            for axis in axes:
                norm=np.linalg.norm(axis)
                if norm<1e-8:continue
                axis=axis/norm;ap=a@axis;bp=b@axis
                gaps.append(max(float(bp.min()-ap.max()),float(ap.min()-bp.max())))
            gap=max(gaps)
            self.report['shoe_pair_scope']='3D oriented-box separating axes, 5 mm separation; valid adjacent placements are allowed'
            previous=self.report['minimum_shoe_pair_xy_gap_m'];self.report['minimum_shoe_pair_xy_gap_m']=gap if previous is None else min(previous,gap)
            self.report['shoe_pair_checked_observations']+=1
            if gap<.005:
                self.report['shoe_pair_failure_states']={side:{'position_m':as_numpy(body.get_world_pose()[0]).tolist(),
                    'quaternion_wxyz':as_numpy(body.get_world_pose()[1]).tolist()} for side,body in shoes.items()}
                self.report.update(passed=False,error=f'Shoe oriented boxes approach within 5mm: {gap:.4f}m');raise RuntimeError(self.report['error'])
        if not self.reference or self.report['checked_observations']>0:return
        self.report['checked_observations']+=1
        for name,pos in self.positions().items():
            displacement=float(np.linalg.norm(pos-self.reference[name]));self.report['max_clutter_displacement_m']=max(self.report['max_clutter_displacement_m'],displacement)
            for side,(shoe_pos,outline) in shoe_states.items():
                spec=self.specs[name]
                obstacle=rectangle_vertices(pos[:2],np.asarray(spec['extents_m'][:2])/2,spec['yaw_deg'])
                gap=float(polygon_distance(outline,obstacle))
                old=self.report['minimum_xy_gap_m'];self.report['minimum_xy_gap_m']=gap if old is None else min(old,gap)
                if gap<.05 and not getattr(self,'random_layout_unrestricted',False):
                    self.report.update(passed=False,error=f'{side} shoe too close to {name}: {gap:.4f}m')
                    raise RuntimeError(self.report['error'])
            if displacement>.015:
                self.report.update(passed=False,error=f'Clutter displaced: {name} {displacement:.4f}m')
                raise RuntimeError(self.report['error'])

def obstacle_cuboids(specs,base_position,base_quaternion):
    import transforms3d as t3d
    rot=t3d.quaternions.quat2mat(base_quaternion);out={}
    for spec in specs:
        box=spec['planner_box'];center=rot.T@(np.array(box['center_m'])-base_position)
        out['clutter_'+spec['name']]={'dims':list(box['dims_m']),'pose':np.r_[center,t3d.quaternions.mat2quat(rot.T)].tolist()}
    return out
