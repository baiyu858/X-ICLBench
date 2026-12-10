"""Motor-only X5 adapters for native RoboDojo articulations and link views."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.x5_execution import X5ArmExpert
from core.common.x5_kinematics import X5Kinematics

def numpy_value(value):
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    return np.asarray(value)

def robot_root(key, stage):
    from pxr import Sdf
    path = key.root_physx_view.prim_paths[0]
    for candidate in (path, path.rsplit('/', 1)[0]):
        if stage.GetPrimAtPath(Sdf.Path(str(candidate) + '/link6')).IsValid():
            return str(candidate)
    raise RuntimeError(f'Cannot locate native X5 links beneath {path}')

class NativeJointView:

    def __init__(self, key):
        self.key = key
        self.dof_names = list(key.joint_names)

    def get_joint_positions(self):
        return numpy_value(self.key.data.joint_pos[0]).copy()

    def get_joint_velocities(self):
        return numpy_value(self.key.data.joint_vel[0]).copy()

class NativeX5Arm(X5ArmExpert):

    def __init__(self, episode, index):
        from isaacsim.core.prims import RigidPrim
        from core.common.asset_paths import asset_root
        self.env = episode
        self.index = index
        self.robot = episode.robots[index]
        self.native_robot = episode.manager.robot_list[index]
        self.names = self.robot.dof_names
        self.arm = [self.names.index(f'joint{joint}') for joint in range(1, 7)]
        self.grip = [self.names.index('joint7'), self.names.index('joint8')]
        config = episode.configs[index]
        self.kine = X5Kinematics(asset_root(episode.repo) / 'Robots/x5/X5A.urdf', config['default_root_pos'], config['default_root_rot'])
        self.root_path = robot_root(self.robot.key, episode.stage)
        self.phase = 'outside_frame'
        self.target = None
        self.commanded = self.robot.get_joint_positions()
        self.finger_views = {}
        for link in ('link7', 'link8'):
            view = RigidPrim(prim_paths_expr=self.root_path + '/' + link, name=f'native_x5_{index}_{link}', reset_xform_properties=False)
            view.initialize()
            self.finger_views[link] = view
        self.command(self.commanded[self.arm], float(self.commanded[self.grip[0]]))

    def pose(self):
        pose = self.env.manager.get_link_pose(self.native_robot, 'link6', env_idx_list=[0], is_relative=False)[0]
        return (np.asarray(pose[:3]), Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix())

    def command(self, joints, grip=0.044):
        self.commanded = self.robot.get_joint_positions()
        self.commanded[self.arm] = joints
        self.commanded[self.grip] = grip
        manager = self.env.manager
        self.env.pending_controls[manager.process_name(self.native_robot.arm_name)] = {'position': np.asarray(joints).tolist(), 'velocity': [0.0] * 6}
        self.env.pending_controls[manager.process_name(self.native_robot.gripper_name)] = {'position': [float(grip)]}
