"""Adapt validated custom_env Franka cuRobo motion to synchronized configurable-rate actions.
World yaw here describes the hand +X direction, not custom_env's jaw-axis yaw.
Collision scope is inherited self/table; full inter-arm/carried-mesh planning is pending.
"""
from pathlib import Path
import math
import json
import numpy as np
import transforms3d as t3d
import yaml
IDENTITY=[0.,0.,0.,1.,0.,0.,0.]

def hand_goal_in_base(tcp,yaw,base_position,base_quaternion,tcp_offset):
    base_rot=t3d.quaternions.quat2mat(base_quaternion)
    rot=t3d.euler.euler2mat(math.pi,0,float(yaw))
    hand=np.asarray(tcp)-rot[:,2]*float(tcp_offset)
    return np.r_[base_rot.T@(hand-np.asarray(base_position)),t3d.quaternions.mat2quat(base_rot.T@rot)].tolist()

def synchronized_actions(paths,fps,dt=.004,time_scale=4.,minimum_seconds=0.):
    if time_scale<1 or fps<=0 or dt<=0:raise ValueError('Invalid motion timing')
    arrays={}
    for side,value in paths.items():
        q=np.asarray(value,dtype=float)
        if q.ndim!=2 or q.shape[1]!=7 or len(q)<1 or not np.isfinite(q).all():raise ValueError('Invalid 7-axis trajectory')
        arrays[side]=q
    duration=max([minimum_seconds,1/fps]+[(len(q)-1)*dt*time_scale for q in arrays.values()])
    count=max(1,math.ceil(duration*fps))
    # Stretch the shorter path to the common duration so both arms start and finish together.
    return {side:np.column_stack([np.interp(np.linspace(0,len(q)-1,count+1),np.arange(len(q)),q[:,j]) for j in range(7)]) for side,q in arrays.items()}

class DualFrankaPlanner:
    def __init__(self,config,asset_root,output,table_z,table_geometry=None,planner_options=None,physics_dt_s=.004,obstacles=()):
        from env.planner_manager.curobo_planner import CuroboPlanner
        self.config=config
        self.planners={}
        source=Path(__file__).with_name('franka_curobo_reference.yml')
        planner=yaml.safe_load(source.read_text());robot=Path(config.get('urdf_path',Path(asset_root)/'Robots/franka/panda.urdf')).parent
        k=planner['robot_cfg']['kinematics'];k['asset_root_path']=str(robot)
        k['urdf_path']=str(robot/'panda.urdf')
        # Planner retract/locked-finger values follow the same authoritative runtime configuration.
        joint_values=dict(zip(config['arm_joint_names'],config['rest_joints']))
        joint_values.update({name:config['gripper_open_m'] for name in config['finger_joint_names']})
        space=k.get('cspace',{});order=space.get('joint_names',[])
        old=space.get('default_joint_position',[0.]*len(order))
        space['default_joint_position']=[float(joint_values.get(name,value)) for name,value in zip(order,old)]
        for name in config['finger_joint_names']:
            if name in k.get('lock_joints',{}):k['lock_joints'][name]=float(config['gripper_open_m'])
        overrides=(planner_options or {}).get('self_collision_buffer_overrides_m',{})
        original_padding=dict(k.get('self_collision_buffer',{}))
        for name,value in overrides.items():
            if name not in k['collision_link_names'] or not math.isfinite(float(value)) or float(value)<0:
                raise ValueError('Invalid per-link planner self-collision padding override')
            k.setdefault('self_collision_buffer',{})[name]=float(value)
        from icl010_collision_audit import audit_start
        per_arm={side:audit_start(k,{**config,'rest_joints':base.get('initial_joint_pos',config['rest_joints']),'arms':{side:base}},table_geometry) for side,base in config['arms'].items()}
        audit={**next(iter(per_arm.values())),'passed':all(a['passed'] for a in per_arm.values()),'per_arm':per_arm}
        audit['padding_overrides_m']=overrides
        audit['original_padding_m']=original_padding
        (Path(output)/'planner_start_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print('[PLANNER START AUDIT] '+json.dumps({'passed':audit['passed'],'minimum_self_gap_m':audit['minimum_self_gap_m'],'padding_overrides_m':overrides}),flush=True)
        if not audit['passed']:
            raise RuntimeError('Configured initial pose violates planner sphere clearance; see planner_start_audit.json')
        destination=Path(output)/'franka_curobo_used.yml'
        destination.write_text(yaml.safe_dump(planner,sort_keys=False))
        names=list(config['arm_joint_names'])
        for side,base in config['arms'].items():
            print('[PLANNER] initialize '+side,flush=True)
            scene_model=None
            if table_geometry is not None:
                base_rot=t3d.quaternions.quat2mat(base['base_quat_wxyz'])
                center=base_rot.T@(np.asarray(table_geometry['center'])-np.asarray(base['base_pos']))
                scene_model={'cuboid':{'table':{'dims':list(table_geometry['size']),'pose':np.r_[center,t3d.quaternions.mat2quat(base_rot.T)].tolist()}}}
            from icl010_clutter import obstacle_cuboids
            if obstacles:
                if scene_model is None:scene_model={'cuboid':{}}
                scene_model['cuboid'].update(obstacle_cuboids(obstacles,np.asarray(base['base_pos']),base['base_quat_wxyz']))
            self.planners[side]=CuroboPlanner(robot_origin_pose=IDENTITY,active_joints_name=names,all_joints=names,dt=physics_dt_s,yml_path=str(destination),table_height=table_z-base['base_pos'][2]-.025,compute_device='cuda:0',scene_model=scene_model)
    def plan(self,current,points,yaws):
        paths={}
        for side,planner in self.planners.items():
            if side not in current:continue
            base=self.config['arms'][side]
            goal=hand_goal_in_base(points[side],yaws[side],base['base_pos'],base['base_quat_wxyz'],self.config['tcp_offset_m'])
            result=None
            for _ in range(3):
                result=planner.plan_path(np.asarray(current[side]).tolist(),goal,IDENTITY)
                if result['status']=='Success':break
            if result['status']!='Success':raise RuntimeError('cuRobo planning failed for '+side+': '+str(result.get('diagnostics')))
            paths[side]=result['position']
        return paths


    def plan_joint_home(self, side, current, goal):
        """Plan a collision-aware joint path to the configured initial arm pose."""
        arm_planner=self.planners[side]
        result=arm_planner.plan_joint(np.asarray(current).tolist(),np.asarray(goal).tolist())
        if result['status']!='Success':
            raise RuntimeError('cuRobo joint-home planning failed for '+side+': '+str(result.get('diagnostics')))
        return result['position']
