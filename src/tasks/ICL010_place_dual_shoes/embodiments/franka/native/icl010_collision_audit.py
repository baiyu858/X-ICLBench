"""CPU audit of the exact planner URDF spheres, additive self-padding and table.
Matches cuRobo's sphere padding geometry; does not replace trajectory validation.
"""
import xml.etree.ElementTree as ET
import numpy as np
import transforms3d as t3d

def forward_kinematics(kinematics,joints):
    tree=ET.parse(kinematics['urdf_path']).getroot()
    transforms={kinematics['base_link']:np.eye(4)}
    pending=list(tree.findall('joint'))
    while pending:
        progress=False
        for joint in pending[:]:
            parent=joint.find('parent').get('link');child=joint.find('child').get('link')
            if parent not in transforms:continue
            origin=joint.find('origin')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            fixed=np.eye(4);fixed[:3,:3]=t3d.euler.euler2mat(*rpy);fixed[:3,3]=xyz
            axis=joint.find('axis');axis=np.fromstring(axis.get('xyz','1 0 0'),sep=' ') if axis is not None else np.array([1,0,0])
            value=joints.get(joint.get('name'),0.);motion=np.eye(4)
            if joint.get('type') in ('revolute','continuous'):motion[:3,:3]=t3d.axangles.axangle2mat(axis,value)
            elif joint.get('type')=='prismatic':motion[:3,3]=axis*value
            transforms[child]=transforms[parent]@fixed@motion
            pending.remove(joint);progress=True
        if not progress:raise ValueError('Disconnected URDF while auditing planner spheres')
    return transforms

def audit_start(kinematics,robot,table=None):
    joints=dict(zip(robot['arm_joint_names'],robot['rest_joints']))
    joints.update({name:robot['gripper_open_m'] for name in robot['finger_joint_names']})
    fk=forward_kinematics(kinematics,joints);spheres=[]
    padding=kinematics.get('self_collision_buffer',{});ignore=kinematics.get('self_collision_ignore',{})
    for name,items in kinematics['collision_spheres'].items():
        for index,item in enumerate(items):
            center=fk[name][:3,:3]@np.asarray(item['center'])+fk[name][:3,3]
            spheres.append((name,index,center,float(item['radius'])))
    pairs=[]
    for i,(a,ai,ac,ar) in enumerate(spheres):
        for b,bi,bc,br in spheres[i+1:]:
            if a==b or b in ignore.get(a,[]) or a in ignore.get(b,[]):continue
            nominal=float(np.linalg.norm(ac-bc))-ar-br
            extra=float(padding.get(a,0)+padding.get(b,0))
            pairs.append({'links':[a,b],'sphere_indices':[ai,bi],'nominal_gap_m':nominal,'padding_sum_m':extra,'padded_gap_m':nominal-extra})
    pairs.sort(key=lambda item:item['padded_gap_m'])
    world={}
    if table is not None:
        half=np.asarray(table['size'])/2;center=np.asarray(table['center'])
        for side,base in robot['arms'].items():
            R=t3d.quaternions.quat2mat(base['base_quat_wxyz']);nearest=[]
            for name,index,c,r in spheres:
                position=R@c+base['base_pos'];d=np.abs(position-center)-half
                gap=float(np.linalg.norm(np.maximum(d,0))+min(float(np.max(d)),0)-r)
                nearest.append({'link':name,'sphere_index':index,'gap_m':gap})
            nearest.sort(key=lambda item:item['gap_m']);world[side]=nearest[:3]
    minimum=pairs[0]['padded_gap_m'] if pairs else None
    ok=(minimum is None or minimum>=0) and all(not entries or entries[0]['gap_m']>=0 for entries in world.values())
    return {'passed':bool(ok),'scope':'configured_initial_pose_spheres_and_table_only','minimum_self_gap_m':minimum,'nearest_self_pairs':pairs[:8],'nearest_table_spheres':world}
