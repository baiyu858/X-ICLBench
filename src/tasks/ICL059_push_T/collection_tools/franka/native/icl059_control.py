"""Local compatibility for native single-arm MetaControl name restoration.

RoboDojo restore_name('ee_joint_state') returns 'arm', although MetaControl
passes that result to get_robot_by_gripper_name, which expects 'ee'. Resolve
known gripper observation keys explicitly; preserve the native control math.
"""
from env.robot_manager.control_manager import MetaControl


class _GripperNameView:
    def __init__(self, manager):
        self._manager = manager

    def __getattr__(self, name):
        return getattr(self._manager, name)

    def restore_name(self, processed_name):
        for robot in self._manager.robot_list:
            if self._manager.process_name(robot.gripper_name) == processed_name:
                return robot.gripper_name
        return self._manager.restore_name(processed_name)


class ICL059MetaControl(MetaControl):
    def get_action(self, robot_manager, env_idx):
        return super().get_action(_GripperNameView(robot_manager), env_idx)


def install_gripper_name_fix(manager):
    """Cover native home/reset calls too, scoped to this manager instance only."""
    if getattr(manager, '_icl059_gripper_name_fix', False):
        return
    original_restore = manager.restore_name

    def restore_name(processed_name):
        for robot in manager.robot_list:
            if manager.process_name(robot.gripper_name) == processed_name:
                return robot.gripper_name
        return original_restore(processed_name)

    manager.restore_name = restore_name
    manager._icl059_gripper_name_fix = True
