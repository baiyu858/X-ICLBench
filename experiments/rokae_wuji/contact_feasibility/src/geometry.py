"""Independent double-precision Coal primitive checks and mesh cross-checks."""
from pathlib import Path
import itertools,json
import numpy as np,coal,trimesh
from scipy.spatial.transform import Rotation

def pose_matrix(p):
    p=np.asarray(p);t=np.eye(4);t[:3,3]=p[:3]
    t[:3,:3]=Rotation.from_quat(p[[4,5,6,3]]).as_matrix();return t
def matrix_pose(t):
    q=Rotation.from_matrix(t[:3,:3]).as_quat();return np.r_[t[:3,3],q[[3,0,1,2]]]
def local_transform(g):
    if g['type']=='enhanced_box':
        t=np.eye(4);t[:3,3]=(np.array(g['lo'])+g['hi'])/2;return t
    return pose_matrix(np.r_[np.fromstring(g.get('pos','0 0 0'),sep=' '),np.fromstring(g.get('quat','1 0 0 0'),sep=' ')])
def shape(g):
    typ=g['type']
    if typ=='enhanced_box':return coal.Box(*(np.array(g['hi'])-g['lo']))
    s=np.fromstring(g['size'],sep=' ')
    if typ=='sphere':return coal.Sphere(s[0])
    if typ=='capsule':return coal.Capsule(s[0],2*s[1])
    if typ=='box':return coal.Box(*(2*s))
    raise ValueError(typ)
def distance(a,ta,b,tb):
    req=coal.DistanceRequest();req.enable_signed_distance=True;req.gjk_tolerance=1e-9;req.epa_tolerance=1e-9
    res=coal.DistanceResult()
    d=coal.distance(a,coal.Transform3s(ta[:3,:3],ta[:3,3]),b,coal.Transform3s(tb[:3,:3],tb[:3,3]),req,res)
    if not np.isfinite(d) or abs(d)>10 or not np.isfinite(np.r_[res.getNearestPoint1(),res.getNearestPoint2(),res.normal]).all():
        raise FloatingPointError(f'Coal signed-distance query failed closed: shapes={type(a).__name__}/{type(b).__name__}, distance={d}, pose_a={ta.tolist()}, pose_b={tb.tolist()}')
    return float(d),np.asarray(res.getNearestPoint1()),np.asarray(res.getNearestPoint2()),np.asarray(res.normal)

class HandGeometry:
    def __init__(self,model_dir):
        self.model_dir = Path(model_dir)
        self.data=json.loads((self.model_dir/'model.json').read_text());self.joints=self.data['joints']
        self.names=self.data['joint_names'];self.links=self.data['link_names']
        self.geoms={r['link']:[(shape(g),local_transform(g)) for g in r['primitive_union']] for r in self.data['geometry']}
        self.source_geoms={};self.source_meshes={}
        for r in self.data['geometry']:
            path=Path(model_dir)/f"{r['link']}_source.obj"
            self.source_meshes[r['link']]=trimesh.load(path,force='mesh')
            mesh=coal.MeshLoader().load(str(path),np.ones(3));mesh.buildConvexHull(True,'Qt')
            self.source_geoms[r['link']]=mesh.convex
        self.excluded={frozenset(p['links']) for p in self.data['self_collision_exclusions']}
        self.limits=np.array([next(j['limits_rad'] for j in self.joints if j['name']==n) for n in self.names])
    def fk(self,palm,q):
        ts={self.data['palm']:pose_matrix(palm)}
        for j in self.joints:
            r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(np.array(j['axis'])*q[self.names.index(j['name'])]).as_matrix()
            ts[j['child']]=ts[j['parent']]@np.array(j['origin_matrix'])@r
        return ts
    def evaluate(self,palm,q,obj,obj_pose):
        ts=self.fk(palm,q);ot=pose_matrix(obj_pose);object_gaps={};contacts=[]
        for link,gs in self.geoms.items():
            vals=[distance(obj,ot,g,ts[link]@local) for g,local in gs]
            k=int(np.argmin([x[0] for x in vals]));d,p1,p2,normal=vals[k]
            object_gaps[link]=d
            if link.endswith('link4'):
                if self.data.get('contact_surface')=='source_visual_convex_hull':
                    d,p1,p2,normal=distance(obj,ot,self.source_geoms[link],ts[link])
                local_point=(p2-ts[link][:3,3])@ts[link][:3,:3]
                nearest,sd,tri=trimesh.proximity.closest_point_naive(self.source_meshes[link],local_point[None])
                contacts.append({'link':link,'distance_m':d,'point_object_world_m':p1.tolist(),
                    'point_hand_world_m':p2.tolist(),'normal_object_outward_world':normal.tolist(),
                    'source_triangle_distance_m':float(sd[0]),'source_triangle_nearest_point_local_m':nearest[0].tolist()})
        source_gaps={link:distance(obj,ot,g,ts[link])[0] for link,g in self.source_geoms.items()}
        pairs=[]
        for a,b in itertools.combinations(self.links,2):
            if frozenset([a,b]) in self.excluded:continue
            ag=self.geoms[a]+[(self.source_geoms[a],np.eye(4))]
            bg=self.geoms[b]+[(self.source_geoms[b],np.eye(4))]
            d=min(distance(ga,ts[a]@la,gb,ts[b]@lb)[0] for ga,la in ag for gb,lb in bg)
            pairs.append({'links':[a,b],'gap_m':d})
        jointgap=float(np.minimum(q-self.limits[:,0],self.limits[:,1]-q).min())
        worst=min(pairs,key=lambda x:x['gap_m'])
        return {'finite':bool(np.isfinite(np.r_[palm,q]).all()),'joint_limit_margin_rad':jointgap,
            'object_gap_per_link_m':object_gaps,'source_visual_hull_object_gaps_m':source_gaps,
            'minimum_object_gap_m':min(min(object_gaps.values()),min(source_gaps.values())),
            'minimum_physx_object_gap_m':min(object_gaps.values()),
            'palm_object_gap_m':min(object_gaps[self.data['palm']],source_gaps[self.data['palm']]),
            'max_source_visual_contact_distance_m':max(abs(v) for k,v in source_gaps.items() if k.endswith('link4')),
            'max_hand_source_triangle_contact_distance_m':max(c['source_triangle_distance_m'] for c in contacts),
            'contacts':contacts,'self_pairs':pairs,'minimum_self_gap_m':worst['gap_m'],'worst_self_pair':worst['links'],
            'max_contact_abs_distance_m':max(abs(x['distance_m']) for x in contacts),
            'self_exclusions':self.data['self_collision_exclusions']}

def object_shape(meta):
    if meta['object_id']=='box':return coal.Box(*meta['dimensions_m'])
    if meta['object_id']=='cylinder':return coal.Cylinder(meta['dimensions_m'][0]/2,meta['dimensions_m'][2])
    raise ValueError('Independent primitive validation supports only declared box/cylinder; mesh arbitrary needs convex decomposition')

def mesh_surface_check(meta,points):
    """True triangle proximity, separate from analytic shape / Coal checks."""
    mesh=trimesh.load(meta['mesh'],force='mesh');inv=np.linalg.inv(pose_matrix(meta['object_pose_wxyz']))
    local=np.asarray(points)@inv[:3,:3].T+inv[:3,3]
    nearest,dist,tri=trimesh.proximity.closest_point_naive(mesh,local)
    return {'triangle_surface_distance_m':dist.tolist(),'triangle_normals_object':mesh.face_normals[tri].tolist(),
        'nearest_object_points_m':nearest.tolist(),'max_triangle_surface_distance_m':float(dist.max())}
