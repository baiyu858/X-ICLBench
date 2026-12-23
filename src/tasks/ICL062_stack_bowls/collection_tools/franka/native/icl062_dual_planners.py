"""Scoped planner identities and actual-base tabletop transforms for dual Franka."""
from contextlib import contextmanager
from icl062_scene import planner_table

@contextmanager
def independent_planners(manager_class,layout):
    original_get=manager_class._get_robot
    original_setup=manager_class._setup_planner
    def get_robot(manager,cfg,idx):
        robot=original_get(manager,cfg,idx)
        robot.embodiment_type_name=robot.robot_name
        robot.robot_name=f'{robot.robot_name}_{idx}'
        return robot
    def setup(manager,robot):
        previous=manager.planner_scene_model
        manager.planner_scene_model=planner_table(layout,robot.entity_origin_pose)
        try:return original_setup(manager,robot)
        finally:manager.planner_scene_model=previous
    manager_class._get_robot=get_robot
    manager_class._setup_planner=setup
    try:yield
    finally:
        manager_class._get_robot=original_get
        manager_class._setup_planner=original_setup
