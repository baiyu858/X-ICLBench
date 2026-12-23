"""Footprint packing in the measured box frame, with remaining-space checks."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon,box
from shapely.affinity import translate
from geometry import world_vertices

TARGETS={name:'pack_box' for name in ('blue_arch','green_long','green_small','red_small','cyan_small')}

def rot(quat):return Rotation.from_quat(np.roll(quat,-1)).as_matrix()

def projected(points):
    xy=np.asarray(points)[:,:2]
    return Polygon(xy[ConvexHull(xy).vertices])

def placement_candidates(name,current,manifest,orientation,limit=12,*,preserve_future=False):
    models={o['label']:o for o in manifest['objects']};container=models['pack_box']
    bp=np.asarray(current['pack_box']['position_m']);br=rot(current['pack_box']['quaternion_wxyz'])
    zero=world_vertices([0,0,0],orientation,models[name])
    local=zero@br;shape=projected(local)
    ix,iy=container['inner_xy_m'];region=box(-ix/2+.002,-iy/2+.002,ix/2-.002,iy/2-.002)
    occupied=[]
    for other in TARGETS:
        if other==name:continue
        local_points=(world_vertices(current[other]['position_m'],current[other]['quaternion_wxyz'],models[other])-bp)@br
        p=projected(local_points)
        if p.intersects(region):occupied.append(p.buffer(.003))
        elif preserve_future:
            # Keep room for targets still outside the box. A locally empty
            # placement must not consume a later object's nominal slot.
            slot=np.asarray(manifest['slots_local_xy'][other]);half=np.asarray(models[other]['extents_m'][:2])/2
            occupied.append(box(*(slot-half),*(slot+half)).buffer(.001))
    ideal=np.asarray(manifest['slots_local_xy'][name])
    grid=[ideal]+[np.array([x,y]) for x in np.linspace(-ix/2,ix/2,37) for y in np.linspace(-iy/2,iy/2,43)]
    grid.sort(key=lambda xy:float(np.linalg.norm(xy-ideal)))
    result=[]
    for xy in grid:
        candidate=translate(shape,xoff=float(xy[0]),yoff=float(xy[1]))
        if not region.covers(candidate) or any(candidate.intersects(p) for p in occupied):continue
        if any(np.linalg.norm(xy-old[:2])<.002 for old in result):continue
        local_center=np.r_[xy,container['floor_z_m']-local[:,2].min()+.002]
        result.append(local_center)
        if len(result)>=limit:break
    return [bp+br@point for point in result]

def validate_nominal_packing(manifest):
    """Reject a nominal five-object pack whose remaining capacity is insufficient."""
    models={o['label']:o for o in manifest['objects']};c=models['pack_box'];ix,iy=c['inner_xy_m']
    region=box(-ix/2+.002,-iy/2+.002,ix/2-.002,iy/2-.002);placed=[]
    for name in TARGETS:
        ext=np.asarray(models[name]['extents_m']);xy=np.asarray(manifest['slots_local_xy'][name])
        shape=box(*(xy-ext[:2]/2),*(xy+ext[:2]/2))
        if not region.covers(shape) or any(shape.buffer(.001).intersects(p) for p in placed):
            raise ValueError('Nominal packing infeasible: '+name)
        placed.append(shape)
    return True
