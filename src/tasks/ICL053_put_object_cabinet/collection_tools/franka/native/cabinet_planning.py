"""Task-local static cabinet core in each Panda planner's base coordinates.

The movable drawer/handle contact region stays outside this core. This is a
planning obstacle only; no physical collider, asset, or task parameter changes.
"""
import copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

MODEL_VERSION=5

def scene_model(layout,cabinet,base_pose):
    from icl061_scene import planner_table
    scene=planner_table(layout,base_pose)
    base=np.asarray(base_pose,dtype=float);br=Rotation.from_quat(base[[4,5,6,3]])
    cr=Rotation.from_euler('z',cabinet['rotate_z_deg'],degrees=True)
    root=np.r_[cabinet['pos_xy'],.767+.8032590483865325*cabinet['scale_z']]
    parts=json.loads((Path(__file__).parents[1]/'configs/cabinet_static_parts.json').read_text())['parts']
    scale=np.array([cabinet['scale_xy'],cabinet['scale_xy'],cabinet['scale_z']])
    q=(br.inv()*cr).as_quat()
    for part in parts:
        low=np.asarray(part['low'])*scale;high=np.asarray(part['high'])*scale
        center=root+cr.apply((low+high)/2);p=br.inv().apply(center-base[:3])
        scene['cuboid'][part['name']]={'dims':np.maximum(high-low,.0001).tolist(),'pose':p.tolist()+q[[3,0,1,2]].tolist()}
    return scene

def update(c):
    from curobo._src.geom.types import SceneCfg
    from env.planner_manager.curobo_planner import CuroboPlanner
    receipts=[]
    for side,robot in c.robots.items():
        current=c.rm.planner[robot.robot_name]
        while hasattr(current,'wrapped'):current=current.wrapped
        scene=scene_model(c.layout,c.cab,robot.entity_origin_pose)
        if set(current.scene_model.get('cuboid',{}))==set(scene['cuboid']):current.cabinet_core_model_version=MODEL_VERSION
        if getattr(current,'cabinet_core_model_version',None)!=MODEL_VERSION:
            # Existing CUDA graphs were allocated with one cuboid (table).
            # Build two-obstacle planners once; thereafter update their fixed
            # storage in place without rebuilding Kit, scene, or cameras.
            new=CuroboPlanner(robot_origin_pose=current.robot_origin_pose,
                              active_joints_name=current.active_joints_name,
                              all_joints=current.all_joints,dt=current.dt,
                              yml_path=current.yml_path,compute_device=str(current.device_cfg.device),
                              scene_model=scene)
            new.cabinet_core_model_version=MODEL_VERSION
            c.rm.planner[robot.robot_name]=new
            c.rm.ik_solver[robot.robot_name]=new
            current=new
            action='fixed cabinet-part storage initialized'
        else:
            cfg=SceneCfg.create(scene)
            current.motion_planner.update_world(cfg)
            current.motion_planner_batch.update_world(cfg)
            current.ik_solver.update_world(cfg)
            current.scene_model=copy.deepcopy(scene)
            action='fixed cabinet-part storage updated'
        receipts.append({'arm':side,'action':action,'scene_model':scene})
    import planner_boundary
    planner_boundary.install(c)
    c.cabinet_planning_receipt={'model_version':MODEL_VERSION,'physical_scene_modified':False,'arms':receipts}
    return c.cabinet_planning_receipt


from contextlib import contextmanager

@contextmanager
def drawer_contact(c,side):
    """Allow intentional task-object contact for a bounded push segment only.

    Free approaches/retreats use the complete core. All robot self-collision,
    table, physical contact, and measured rollout checks remain active.
    """
    planner=c.rm.planner[c.robots[side].robot_name]
    while hasattr(planner,'wrapped'):planner=planner.wrapped
    checkers=[]
    obstacle_names=[name for name in planner.scene_model.get('cuboid',{}) if name.startswith('cabinet_')]
    if obstacle_names:
        for solver in (planner.motion_planner,planner.motion_planner_batch,planner.ik_solver):
            checker=solver.scene_collision_checker
            if all(checker is not x for x in checkers):checkers.append(checker)
    try:
        for checker in checkers:
            for name in obstacle_names:checker.enable_obstacle(name,False)
        yield
    finally:
        for checker in checkers:
            for name in obstacle_names:checker.enable_obstacle(name,True)
