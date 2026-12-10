"""Task-local execution limits for the original-speed, forty-second pilot."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
PROFILE = dict(name='black_face_single_sweep_40s_v5', planner_interpolation_dt_s=0.006, joint_speed_rad_s=7.0, link6_speed_m_s=2.0, minimum_motion_s=0.01, motion_settle_s=0.004, wipe_joint_speed_rad_s=1.2, wipe_link6_speed_m_s=0.2, touch_joint_speed_rad_s=0.25, touch_link6_speed_m_s=0.005, working_face_descent_speed_m_s=0.01, maximum_measured_joint_speed_rad_s=5.0, maximum_measured_link6_speed_m_s=1.54, maximum_tracking_error_rad=0.05, maximum_episode_s=40.0, video_fps=30.0)
