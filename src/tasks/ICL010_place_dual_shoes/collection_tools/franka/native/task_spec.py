"""ICL010 pose evaluation; positions in meters, toe vectors in world frame."""
import math

def evaluate(actual, targets, position_tolerance=.025, angle_tolerance_deg=10, height_tolerance=.015):
    result={}
    for label,target in targets.items():
        pose=actual[label];p=pose['position'];q=target['position'];toe=pose['toe_direction']
        norm=math.sqrt(sum(x*x for x in toe))
        if norm<1e-9: raise ValueError('Invalid zero toe direction')
        desired=target['toe_direction'];dn=math.sqrt(sum(x*x for x in desired))
        if dn<1e-9: raise ValueError('Invalid zero target direction')
        angle=math.degrees(math.acos(max(-1,min(1,sum(a*b for a,b in zip(toe,desired))/(norm*dn)))))
        xy=math.hypot(p[0]-q[0],p[1]-q[1]);z=abs(p[2]-q[2])
        upright=pose.get('up_direction',[0,0,0]);un=math.sqrt(sum(x*x for x in upright))
        up=un>1e-9 and upright[2]/un>=math.cos(math.radians(10))
        result[label]={'xy_error_m':xy,'z_error_m':z,'toe_error_deg':angle,'upright':up,'success':xy<=position_tolerance and z<=height_tolerance and angle<=angle_tolerance_deg and up}
    return {'success':bool(result) and all(r['success'] for r in result.values()),'objects':result}
