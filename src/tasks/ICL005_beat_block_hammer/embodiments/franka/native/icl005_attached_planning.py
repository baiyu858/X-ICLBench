"""Native cuRobo attachment and whole-sequence route checks."""
import numpy as np
from icl005_franka_planning import hammer_spheres, quaternion


def attach_hammer(planner, relative, current):
    import torch
    from curobo._src.collision.attachment_manager import AttachmentManager
    rp, rr = relative
    balls=hammer_spheres().copy()
    balls[:,:3]=balls[:,:3]@rr.T+rp
    tensor=torch.as_tensor(balls,dtype=torch.float32,device=planner.device_cfg.device)
    managers=[];seen=set()
    # Each solver can own separate kinematics buffers. Update both IK and
    # trajectory optimizers so seed screening sees the carried tool as well.
    solvers=[planner.motion_planner.ik_solver,planner.motion_planner.trajopt_solver,planner.ik_solver]
    for solver in solvers:
        k=solver.kinematics
        key=id(k.config.kinematics_config)
        if key in seen:continue
        seen.add(key)
        manager=AttachmentManager(k,device_cfg=planner.device_cfg)
        manager.update(tensor,planner._build_joint_state(current),link_name='attached_object')
        managers.append(manager)
    return managers,len(balls)


def choose_native_heading(audit,planner,robot,start,initial,initial_rotation,table_z,preferred,report,save):
    from icl005_manipulation_geometry import hammer_rotation_for_heading,hammer_collision_vertices
    from icl005_strike_contract import FACE_CENTER,BLOCK_HALF_HEIGHT
    hp,hr=audit.pose('hammer');rp,rr=audit.attachment_relative
    bp,br=audit.pose('block');surface=bp+br[:,2]*BLOCK_HALF_HEIGHT
    place=initial.copy();place[2]=table_z-float((hammer_collision_vertices()@initial_rotation.T)[:,2].min())+.003
    audits=[]
    for heading in dict.fromkeys([preferred,90.,0.,180.,270.]):
        strike=hammer_rotation_for_heading(heading)
        route=[('lift',hp+[0.,0.,.18],hr),('reorient',hp+[0.,0.,.18],strike)]
        route += [(phase,surface+br[:,2]*height-strike@FACE_CENTER,strike)
                  for phase,height in [('approach_block',.10),('strike',-.0015),('retreat_block',.10)]]
        route += [('carry_return',place+[0.,0.,.18],strike),('reorient_return',place+[0.,0.,.18],initial_rotation),('place',place,initial_rotation)]
        q=np.array(start);checks=[]
        for phase,center,rotation in route:
            er=rotation@rr.T;goal=(center-er@rp).tolist()+quaternion(er)
            path=planner.plan_path(q,goal,robot.entity_origin_pose)
            checks.append({'phase':phase,'status':path['status'],'diagnostics':path.get('diagnostics')})
            if path['status']!='Success':break
            q=np.asarray(path['position'][-1])
        audits.append({'heading_deg':heading,'checks':checks})
        report['native_sequence_screen']=audits;save()
        if len(checks)==len(route) and all(c['status']=='Success' for c in checks):
            report['selected_strike_heading_deg']=heading;save();return strike
    raise RuntimeError('No collision-aware native heading completes the held-tool route')
