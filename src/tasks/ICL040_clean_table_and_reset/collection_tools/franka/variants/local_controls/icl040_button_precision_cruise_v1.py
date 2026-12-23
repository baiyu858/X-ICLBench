from pathlib import Path
import ast, json, hashlib

B = Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116')
P = Path('/autodl-fs/data/kangning/icl040_clean_table_and_reset_20261109/project/ICL040_clean_table_and_reset/run_icl040_episode.py')
s = P.read_text()
backup = B/'control/run_episode_before_button_precision_cruise_v1.py'
if not backup.exists():
    backup.write_text(s)

def replace(old, new):
    global s
    assert s.count(old) == 1, old[:100]
    s = s.replace(old, new)

if 'vertical_cruise_enabled' not in s:
    replace("            if vertical_release_segment:\n                reference=linear_contact_reference(vertical_start,position,arr(pos[0]),max(.004,float(motion.get('vertical_release_speed_m_s',.06))/fps))", """            vertical_cruise_enabled=(vertical_release_segment and motion.get('vertical_cruise_enabled',False)
                and distance>.04 and not (label.endswith('_lift') and initial_distance-distance<.025))
            if vertical_release_segment:
                lookahead=float(motion.get('vertical_cruise_lookahead_m',.008)) if vertical_cruise_enabled else .004
                reference=linear_contact_reference(vertical_start,position,arr(pos[0]),max(lookahead,float(motion.get('vertical_release_speed_m_s',.06))/fps))""")
    replace("            if vertical_release_segment:\n                position_step=.003\n                joint_step=.015\n                gain=.8", """            if vertical_release_segment:
                position_step=.008 if vertical_cruise_enabled else .003
                joint_step=.03 if vertical_cruise_enabled else .015
                gain=1.2 if vertical_cruise_enabled else .8""")
    replace("                requested=requested.clamp(-maximum,maximum)", """                if vertical_cruise_enabled:
                    maximum=float(motion.get('vertical_cruise_max_joint_velocity_rad_s',.7))
                requested=requested.clamp(-maximum,maximum)""")
    replace("                delta=float(1.5 if vertical_release_segment else motion['wipe_max_joint_acceleration_rad_s2'])/fps", """                delta=float((2.5 if vertical_cruise_enabled else 1.5) if vertical_release_segment else motion['wipe_max_joint_acceleration_rad_s2'])/fps""")
    ast.parse(s)
    P.write_text(s)

# Pilot only: promote settings to the 75 layouts after physical validation.
p = B/'plan/pilot_scene.json'
scene = json.loads(p.read_text())
before = B/'plan/pilot011_input.json'
if not before.exists():
    before.write_text(p.read_text())
for item in scene['objects']:
    if item['name'] in ('round_blue', 'round_green'):
        item['grasp_position_tolerance_m'] = .0015
scene['motion'].update(vertical_cruise_enabled=True,
    vertical_cruise_lookahead_m=.008, vertical_cruise_max_joint_velocity_rad_s=.7)
scene['pilot_diagnostic'] = dict(
    purpose='Button preclose TCP convergence at 1.5 mm; faster vertical cruise with gentle initial lift and final 4 cm; XY/orientation and displacement guards retained',
    formal_plan_modified=False, previous_trial='clean_pilot_collision_guard_011',
    physical_validation_required=True)
p.write_text(json.dumps(scene, indent=2))
for name in ('logs','jobs','leases','attempts','review'):
    (B/name).mkdir(exist_ok=True)
print(json.dumps(dict(prepared=True, pilot_scene_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    code_sha256=hashlib.sha256(P.read_bytes()).hexdigest(), formal_layouts_modified=False)))
