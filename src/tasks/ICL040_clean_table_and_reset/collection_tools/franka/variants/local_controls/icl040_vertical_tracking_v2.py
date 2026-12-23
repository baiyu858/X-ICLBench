from pathlib import Path
import ast,json
B=Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116')
P=Path('/autodl-fs/data/kangning/icl040_clean_table_and_reset_20261109/project/ICL040_clean_table_and_reset/run_icl040_episode.py')
s=P.read_text();backup=B/'control/run_episode_before_vertical_tracking_v2.py'
if not backup.exists():backup.write_text(s)
def replace(a,b):
 global s
 assert s.count(a)==1,a[:100]
 s=s.replace(a,b)
if 'vertical_release_max_joint_velocity_rad_s' not in s:
 replace("        if timeout is None:\n            timeout=max(12.,initial_distance/.03+6.)", "        if timeout is None:\n            timeout=max(20. if vertical_release_segment else 12.,initial_distance/.03+6.)")
 replace("float(motion.get('vertical_release_speed_m_s',.06))/fps)","max(.004,float(motion.get('vertical_release_speed_m_s',.06))/fps))")
 replace("            if linear_wipe and motion.get('wipe_velocity_feedforward',False):", "            if vertical_release_segment or (linear_wipe and motion.get('wipe_velocity_feedforward',False)):")
 replace("                maximum=float(motion['wipe_max_joint_velocity_rad_s'])", "                maximum=float(motion.get('vertical_release_max_joint_velocity_rad_s',.4) if vertical_release_segment else motion['wipe_max_joint_velocity_rad_s'])")
 replace("                delta=float(motion['wipe_max_joint_acceleration_rad_s2'])/fps", "                delta=float(1.5 if vertical_release_segment else motion['wipe_max_joint_acceleration_rad_s2'])/fps")
 replace("        raise RuntimeError(f'{label}: measured TCP failed to converge; distance={distance:.4f} angle={angle:.4f}')", """        if vertical_release_segment:
            report.setdefault('item_checks',[]).append(dict(object=label.split('_lower')[0],passed=False,reason='vertical_motion_timeout',distance_m=distance,max_xy_deviation_m=vertical_max_xy,max_angle_deviation_rad=vertical_max_angle,start_tcp_m=vertical_start.tolist(),end_tcp_m=arr(hand(side)[0][0]).tolist()))
        raise RuntimeError(f'{label}: measured TCP failed to converge; distance={distance:.4f} angle={angle:.4f}')""")
 ast.parse(s);P.write_text(s)
scene=json.loads((B/'plan/pilot_scene.json').read_text())
scene['motion']['vertical_release_max_joint_velocity_rad_s']=.4
scene['pilot_diagnostic']={'purpose':'Vertical lowering with bounded joint velocity feedforward and 4mm reference lookahead; retain XY/orientation locks','formal_plan_modified':False}
(B/'plan/pilot_scene.json').write_text(json.dumps(scene,indent=2))
for n in ('logs','jobs','leases','attempts','review'):(B/n).mkdir(exist_ok=True)
print('Vertical tracking v2 prepared with XY/orientation locks and measured deviation gate unchanged.')
