"""Conservative shoe/clutter clearance checks at observation instants."""
import numpy as np
import transforms3d as t3d
from itertools import product

def as_numpy(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.array(value,dtype=float,copy=True)

class ClutterGuard:
    def __init__(self,specs,bodies):
        self.specs={s['name']:s for s in specs};self.bodies=bodies;self.reference={}
        self.shoe_corners=np.array(list(product([-.13,.13],[-.050537,.050537],[0.,.133633])))
        self.report={'passed':True,'checked_observations':0,'shoe_pair_checked_observations':0,'minimum_shoe_pair_xy_gap_m':None,'minimum_xy_gap_m':None,'max_clutter_displacement_m':0.,'clearance_threshold_m':.05,'displacement_threshold_m':.015,'shoe_radius_mode':'maximum XY projection of measured oriented shoe bounding-box corners','scope':'30 Hz conservative XY enclosing disks and settled clutter displacement; not a continuous collision proof'}
    def positions(self):return {n:as_numpy(b.get_world_pose()[0]) for n,b in self.bodies.items()}
    def start(self):
        self.reference=self.positions()
        for name,pos in self.reference.items():
            if np.linalg.norm(pos[:2]-self.specs[name]['pos_xy_m'])>.015:raise RuntimeError('Clutter moved outside initial layout while settling: '+name)
    def check(self,shoes):
        shoe_states={}
        for side,body in shoes.items():
            pos,quat=body.get_world_pose();corners=self.shoe_corners@t3d.quaternions.quat2mat(as_numpy(quat)).T
            shoe_states[side]=(as_numpy(pos),float(np.linalg.norm(corners[:,:2],axis=1).max()))
        if len(shoe_states)==2:
            (ap,ar),(bp,br)=shoe_states.values();gap=float(np.linalg.norm(ap[:2]-bp[:2])-ar-br)
            previous=self.report['minimum_shoe_pair_xy_gap_m'];self.report['minimum_shoe_pair_xy_gap_m']=gap if previous is None else min(previous,gap)
            self.report['shoe_pair_checked_observations']+=1
            if gap<.05:
                self.report.update(passed=False,error=f'Shoes too close during dual-arm motion: {gap:.4f}m');raise RuntimeError(self.report['error'])
        if not self.reference:return
        self.report['checked_observations']+=1
        for name,pos in self.positions().items():
            displacement=float(np.linalg.norm(pos-self.reference[name]));self.report['max_clutter_displacement_m']=max(self.report['max_clutter_displacement_m'],displacement)
            for side,(shoe_pos,radius) in shoe_states.items():
                gap=float(np.linalg.norm(shoe_pos[:2]-pos[:2])-radius-self.specs[name]['radius_xy_m'])
                old=self.report['minimum_xy_gap_m'];self.report['minimum_xy_gap_m']=gap if old is None else min(old,gap)
                if gap<.05:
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
