"""Distances between yaw-rotated shoe outer rectangles and the box outline.

Metric: the 0.260 x 0.101074m shoe outer rectangle rotates with the shoe.
This is an oriented outer-rectangle metric, not a detailed mesh-silhouette metric.
"""
import math

def rectangle_vertices(center, half, yaw_deg=0.):
    t=math.radians(yaw_deg);c,s=math.cos(t),math.sin(t)
    return [(center[0]+c*x-s*y,center[1]+s*x+c*y)
            for x,y in [(-half[0],-half[1]),(half[0],-half[1]),
                        (half[0],half[1]),(-half[0],half[1])]]

def polygons_overlap(a,b):
    for poly in (a,b):
        for i,p in enumerate(poly):
            q=poly[(i+1)%len(poly)];axis=(-(q[1]-p[1]),q[0]-p[0])
            pa=[v[0]*axis[0]+v[1]*axis[1] for v in a]
            pb=[v[0]*axis[0]+v[1]*axis[1] for v in b]
            if max(pa)<min(pb) or max(pb)<min(pa):return False
    return True

def point_segment_distance(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy)))
    return math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)

def polygon_distance(a,b):
    if polygons_overlap(a,b):return 0.
    return min([point_segment_distance(p,b[i],b[(i+1)%len(b)]) for p in a for i in range(len(b))]
              +[point_segment_distance(p,a[i],a[(i+1)%len(a)]) for p in b for i in range(len(a))])

def shoe_box_outline_gap(shoe,box):
    half=[v/2+box['wall_thickness_m'] for v in box['inner_size_xy_m']]
    return polygon_distance(rectangle_vertices(shoe['pos'][:2],[.13,.050537],shoe['yaw_deg']),
                            rectangle_vertices(box['center_xy_m'],half))
