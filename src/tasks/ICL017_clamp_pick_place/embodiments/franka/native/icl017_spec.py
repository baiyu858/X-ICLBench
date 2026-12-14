"""Verify settled object centres and footprints inside the designated receivers."""
import math

def evaluate(actual, targets, position_tolerance=.04, angle_tolerance_deg=180, receivers=None):
    objects={}
    for name,t in targets.items():
        pose=actual[name];p=pose['position'];q=t['position']
        xy=math.hypot(p[0]-q[0],p[1]-q[1]);z=abs(p[2]-q[2]);inside=True
        if receivers:
            side='left' if name in ('banana','green_block') else 'right'
            receiver=next(iter(receivers.values())) if len(receivers)==1 else receivers[side];cx,cy=receiver['center_xy_m'];radius=receiver['radius_m']-.006
            if name in ('banana','green_block'):
                hx,hy=(.07,.0263) if name=='banana' else (.0275,.018)
                yaw=math.atan2(pose['toe_direction'][1],pose['toe_direction'][0]);co=math.cos(yaw);si=math.sin(yaw)
                inside=all(math.hypot(p[0]+co*x-si*y-cx,p[1]+si*x+co*y-cy)<=radius for x in (-hx,hx) for y in (-hy,hy))
            else:
                inside=math.hypot(p[0]-cx,p[1]-cy)+(.032 if name=='orange' else .03)<=radius
        objects[name]={'xy_error_m':xy,'z_error_m':z,'inside_receiver':inside,'success':xy<=position_tolerance and z<=.02 and inside}
    return {'success':bool(objects) and all(x['success'] for x in objects.values()),'objects':objects}
