"""Hard FK gate before constructing motion planners; recorded real PhysX + MJCF."""
import json
import numpy as np
from .common import ROOT,STAGE2,save
from rokae_wuji_stage2.kinematics import PalmKinematics,pose_error,matrix_pose,pose_matrix

def validate(models,output):
    import torch
    from curobo.types import JointState
    traces=np.load(STAGE2/'runs/full_01/trajectory_250hz.npz')
    accepted=json.loads((STAGE2/'runs/full_01/joint_mapping.json').read_text())
    frames=json.loads((STAGE2/'runs/full_01/frame_jacobian_validation.json').read_text())
    summaries={};samples=[]
    for i,side in enumerate(('left','right')):
        model=models[side];report=json.loads((ROOT/f'models/{side}/model_report.json').read_text())
        assert model.get_dof()==7 and list(model.joint_names)==report['curobo_joint_names']
        source=PalmKinematics(report['source_mjcf'],side)
        base=frames[side]['root_pose_xyz_wxyz'];base_matrix=pose_matrix(base)
        arm=accepted[side]['arm_indices']
        indices=np.unique(np.linspace(0,len(traces['q_actual'])-1,81,dtype=int))
        actual=traces['q_actual'][indices,i][:,arm]
        limits=np.array(accepted[side]['position_limits_rad'])[arm]
        rng=np.random.default_rng(731+i)
        random=rng.uniform(limits[:,0]+.04,limits[:,1]-.04,size=(40,7))
        values=np.r_[actual,random]
        js=JointState.from_position(torch.as_tensor(values,dtype=torch.float32,device='cuda:0'),joint_names=list(model.joint_names))
        kin=model.compute_kinematics(js);p=kin.tool_poses.get_link_pose(report['palm_tcp'])
        poses=np.c_[p.position.detach().cpu().numpy().reshape(-1,3),p.quaternion.detach().cpu().numpy().reshape(-1,4)]
        source_errors=[];physx_errors=[]
        for j,(q,local) in enumerate(zip(values,poses)):
            world=matrix_pose(base_matrix@pose_matrix(local));expected,_=source.evaluate(q,base)
            err=pose_error(world,expected);source_errors.append(err)
            entry={'side':side,'arm_q':q.tolist(),'curobo_palm_world':world.tolist(),'source_palm_world':expected.tolist(),
                   'source_position_error_m':err[0],'source_rotation_error_rad':err[1]}
            if j<len(indices):
                physical=traces['tcp_actual'][indices[j],i];e=pose_error(world,physical);physx_errors.append(e)
                entry.update(accepted_physx_trace_index=int(indices[j]),physx_palm_world=physical.tolist(),physx_position_error_m=e[0],physx_rotation_error_rad=e[1])
            samples.append(entry)
        se=np.array(source_errors);pe=np.array(physx_errors)
        success=bool(np.max(se[:,0])<2e-5 and np.max(se[:,1])<2e-4 and np.max(pe[:,0])<2e-4 and np.max(pe[:,1])<2e-3)
        summaries[side]={'passed':success,'dof':model.get_dof(),'joint_names':list(model.joint_names),'tool_frames':list(model.tool_frames),
                         'source_samples':len(values),'accepted_physx_samples':len(indices),
                         'max_source_position_error_m':float(se[:,0].max()),'max_source_rotation_error_rad':float(se[:,1].max()),
                         'max_physx_position_error_m':float(pe[:,0].max()),'max_physx_rotation_error_rad':float(pe[:,1].max()),
                         'thresholds':{'source_position_m':2e-5,'source_rotation_rad':2e-4,'physx_position_m':2e-4,'physx_rotation_rad':2e-3}}
    save(output/'fk_samples.json',samples);save(output/'fk_validation.json',summaries)
    if not all(x['passed'] for x in summaries.values()):raise RuntimeError('FK gate failed; do not construct planners')
    return summaries
