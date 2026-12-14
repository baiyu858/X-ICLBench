"""Measured-grip Cartesian transport with native feasibility and exact reversal."""
import json
import numpy as np
import torch
from core.common.x5_kinematics import cartesian_joint_path
from core.common.curobo_execution import episode_backend
from core.common.curobo_planning import resample_path
from .geometry import quaternion_wxyz_to_rotation
from .v45_path_guard import validate_table_path

def validate(episode, arm, path, phase):
    episode._check_closed_press_mesh_path(arm,path,phase)
    validate_table_path(episode,arm.index,path,phase)
    backend=episode_backend(episode)
    backend.refresh(arm.index,'toy_camera',phase)
    graph=backend.planner.motion_planner.graph_planner
    if graph is None:raise RuntimeError('Native feasibility checker unavailable')
    samples=torch.as_tensor(path,device=graph.device_cfg.device,dtype=graph.device_cfg.dtype)
    feasible=graph.check_samples_feasibility(samples).reshape(-1)
    report=dict(phase=phase,points=len(path),hard_feasible=bool(feasible.numel()==len(path) and feasible.all().item()))
    episode.result.setdefault('audited_camera_transport_checks',[]).append(report)
    if not report['hard_feasible']:raise RuntimeError('Native camera transport rejected: '+str(report))

def execute(episode, path, phase, grip):
    arm=episode.active_arm;other=episode.arms[1-arm.index]
    other_q=other.robot.get_joint_positions()[other.arm].copy()
    other_grip=float(np.mean(other.robot.get_joint_positions()[other.grip]))
    arm.mark(phase)
    for i,q in enumerate(path):
        arm.command(q,grip);other.command(other_q,other_grip);episode.step()
        if i%25==0:episode._grasp_drift()

def move(episode, position, quaternion, seconds, phase, grip):
    from .motion_timing import seconds as retimed_seconds
    seconds=retimed_seconds(episode,seconds,phase)
    arm=episode.active_arm;state=episode.states()['toy_camera']
    ep,er=arm.pose();cr=quaternion_wxyz_to_rotation(state['quaternion_wxyz'])
    relative_r=er.T@cr;relative_t=er.T@(np.array(state['position_m'])-ep)
    goal_r=quaternion_wxyz_to_rotation(quaternion)@relative_r.T
    goal_p=np.array(position)-goal_r@relative_t
    current=arm.robot.get_joint_positions()[arm.arm].copy()
    waypoints=cartesian_joint_path(arm.kine,ep,er,goal_p,goal_r,current,
        seconds=seconds,position_step=.003,max_joint_step=.05)
    path=resample_path(np.vstack((current,waypoints)),int(round(seconds/episode.physics_dt)))
    validate(episode,arm,path,phase)
    episode._camera_press_transport_origin=dict(position_m=list(state['position_m']),quaternion_wxyz=list(state['quaternion_wxyz']))
    episode._capture_camera_carry_path=[current.tolist()]
    try:
        execute(episode,path,phase,grip)
        episode._servo_camera_pose(position,quaternion,seconds=1.2)
        episode._camera_press_transport_path=np.asarray(episode._capture_camera_carry_path,float)
    finally:
        episode._capture_camera_carry_path=None
    with (episode.output_dir/'camera_press_transport_paths.jsonl').open('a') as f:
        f.write(json.dumps(dict(phase=phase,positions_rad=episode._camera_press_transport_path.tolist()))+'\n')

def reverse(episode, grip):
    arm=episode.active_arm;phase='return_camera_reverse_transport'
    path=episode._camera_press_transport_path[::-1].copy()
    current=arm.robot.get_joint_positions()[arm.arm]
    if float(np.max(np.abs(current-path[0])))>.025:
        raise RuntimeError('Measured holding arm cannot join recorded reverse transport')
    validate(episode,arm,path,phase);execute(episode,path,phase,grip)
    origin=episode._camera_press_transport_origin
    episode._servo_camera_pose(origin['position_m'],origin['quaternion_wxyz'],seconds=1.2)
    episode.result['camera_press_transport_reversed']=dict(points=len(path),policy='exact_reverse_of_executed_commands_including_refinement')
