"""Read and compare the actual resident cameras and robot states before capture."""
import json
import numpy as np

def prepare_native_reset(env,common):
    """Restore the original factory setup before native source-layout settling.

    apply_native_home mutates default_joint_pos. Without restoring it, a reused
    scene settles new objects against the previous side-specific home rather
    than the configuration's original factory pose. Recorded homes are applied
    and independently checked after reset, exactly as on first initialization.
    """
    import torch
    r=common['robot'];records=[]
    for asset in env.robot_manager.robot_key:
        q=asset.data.default_joint_pos.clone()
        for name,value in zip(r['arm_joint_names'],r['initial_joint_pos']):q[:,asset.joint_names.index(name)]=value
        for name in r['finger_joint_names']:q[:,asset.joint_names.index(name)]=r['gripper_open_m']
        asset.data.default_joint_pos[:]=q
        asset.write_joint_state_to_sim(q,torch.zeros_like(q));asset.set_joint_position_target(q)
        records.append(q[0].detach().cpu().numpy().tolist())
    return dict(source='canonical franka.yml robot.initial_joint_pos; same factory initialization as first scene',
                recorded_home_changed=False,source_objects_moved=False,joint_states=records)

def inspect(env,common,out):
    from pxr import UsdGeom,Usd
    from scipy.spatial.transform import Rotation
    def matrix(prim):return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    stage=env.scene_manager.stage;manager=env.camera_manager
    names=list(manager.camera_names[0]);assert len(names)==5
    result=dict(passed=False,physics_dt_s=float(env.dt),cameras={},robots={})
    assert abs(env.dt-common['physics']['dt_s'])<1e-12
    for camera in manager.cameras[0]:
        name=names[len(result['cameras'])]
        expected=common['cameras']['head' if name=='cam_head' else 'wrist'] if name in ('cam_head','cam_left_wrist','cam_right_wrist') else common['cameras']['front'][name]
        prim=stage.GetPrimAtPath(camera.prim_path);usd=UsdGeom.Camera(prim)
        optics=dict(focal_length_mm=float(usd.GetFocalLengthAttr().Get()),
                    horizontal_aperture_mm=float(usd.GetHorizontalApertureAttr().Get()),
                    vertical_aperture_mm=float(usd.GetVerticalApertureAttr().Get()),
                    clipping_range_m=list(usd.GetClippingRangeAttr().Get()),resolution=list(camera.get_resolution()))
        for key in ['focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m','resolution']:
            assert np.allclose(optics[key],expected[key],rtol=0,atol=1e-5),(name,key,optics[key],expected[key])
        transform=matrix(prim);frame='world'
        if name.endswith('_wrist'):
            anchor=prim.GetParent()
            while anchor and anchor.GetName()!=expected['mount_link']:anchor=anchor.GetParent()
            assert anchor and anchor.GetName()=='panda_hand'
            transform=np.linalg.inv(matrix(anchor))@transform;frame='panda_hand'
        rotation=Rotation.from_quat(np.asarray(expected['quat_wxyz'])[[1,2,3,0]]).as_matrix()
        error=float(np.max(np.abs(transform[:3,3]-expected['pos'])))
        rotation_error=float(np.max(np.abs(transform[:3,:3]-rotation)))
        assert error<1e-5 and rotation_error<1e-5,(name,error,rotation_error)
        result['cameras'][name]=dict(passed=True,prim_path=camera.prim_path,frame=frame,
            actual_optics=optics,actual_matrix=transform.tolist(),position_max_error_m=error,rotation_matrix_max_error=rotation_error)
    rm=env.robot_manager
    for side,robot,asset in zip(['left','right'],rm.robot_list,rm.robot_key):
        pos=asset.data.root_pos_w[0].detach().cpu().numpy();quat=asset.data.root_quat_w[0].detach().cpu().numpy()
        arm=np.asarray(rm.get_joint(robot)[0]);fingers=np.asarray(rm.get_end_effector_real_val(robot)[0])
        expected=common['robot']['arms'][side]
        assert np.allclose(pos,expected['base_pos'],atol=1e-5,rtol=0)
        assert min(np.linalg.norm(quat-expected['base_quat_wxyz']),np.linalg.norm(quat+np.asarray(expected['base_quat_wxyz'])))<1e-5
        assert np.max(np.abs(arm-expected['initial_joint_pos']))<1e-4
        assert np.max(np.abs(fingers-common['robot']['gripper_open_m']))<1e-5
        result['robots'][side]=dict(passed=True,base_pos=pos.tolist(),base_quat_wxyz=quat.tolist(),initial_joint_pos=arm.tolist(),initial_fingers_m=fingers.tolist())
    result['passed']=True
    (out/'hardware_readback.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
