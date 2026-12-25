"""Sample exact link/table geometry before accepting a native planned route."""
import numpy as np
from .v41_layout import robot_boxes

def validate_table_path(episode,index,path,phase):
    from core.common.x5_grasp_geometry import triangles_intersect_box
    path=np.asarray(path);grip=np.asarray(episode.arms[index].robot.get_joint_positions()[episode.arms[index].grip])
    points=[path[0]]
    for a,b in zip(path[:-1],path[1:]):
        count=max(1,int(np.ceil(np.max(np.abs(b-a))/.03)))
        points.extend(a+(b-a)*t for t in np.linspace(0,1,count+1)[1:])
    data=episode._v39_robot_geometry;names=list(data['bounds']);table_center=episode._side_table_center;table_half=episode._side_table_half+.005
    record=dict(phase=phase,arm=index,planned_knots=len(path),mesh_samples=len(points),table_margin_m=.005,passed=False,gripper_positions_m=grip.tolist())
    episode.result.setdefault('planned_table_mesh_checks',[]).append(record)
    if index==0 and phase in ('side_hover','side_lower','approach_camera') and np.max(path[:,3])>1.76:
        record['rejected_joint4_max_rad']=float(np.max(path[:,3]));raise RuntimeError('Avoid observed folded-wrist interference region: '+str(record))
    for k,q in enumerate(points):
        c,r,h=robot_boxes(data,[episode.configs[index]],[np.r_[q,grip]])
        extent=np.einsum('nij,nj->ni',np.abs(r),h)
        overlap=np.all(np.abs(c-table_center)<=extent+table_half,axis=1)
        for j in np.flatnonzero(overlap):
            name=names[j]
            if name in ('base_link','link1'):continue
            lo,hi=map(np.asarray,data['bounds'][name]);local_center=(lo+hi)/2
            triangles=(episode._side_link_triangles[name]-local_center)@r[j].T+c[j]
            if np.any(triangles_intersect_box(triangles-table_center,table_half)):
                record.update(failed_link=name,failed_sample=k)
                raise RuntimeError('Planned route rejected before execution: '+str(record))
    record['passed']=True
