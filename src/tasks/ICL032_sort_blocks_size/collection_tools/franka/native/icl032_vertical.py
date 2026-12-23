"""Keep XY and hand orientation fixed during vertical grasp trajectories."""
def plan_vertical(planner,start,goal,base):
    from curobo.types import ToolPoseCriteria
    native=planner.motion_planner
    defaults={f:ToolPoseCriteria(device_cfg=planner.device_cfg) for f in native.tool_frames}
    criteria=dict(defaults)
    # cuRobo v2 axes are x,y,z,roll,pitch,yaw. Terminal Z stays constrained.
    criteria[planner.ee_link]=ToolPoseCriteria(
        terminal_pose_axes_weight_factor=[1.,1.,1.,1.,1.,1.],
        non_terminal_pose_axes_weight_factor=[1.,1.,0.,1.,1.,1.],
        terminal_pose_convergence_tolerance=[.001,.02],
        device_cfg=planner.device_cfg)
    native.update_tool_pose_criteria(criteria)
    try:return planner.plan_path(start,goal,base)
    finally:native.update_tool_pose_criteria(defaults)
