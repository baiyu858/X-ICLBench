"""One scoped qualification: adaptive measured hex seating without layout010 pregrasp overrides."""
from pathlib import Path
import hotload
adaptive=hotload.load('general_hex_reference_v21',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
_LAYOUT_SHA='a7eb9412afa56a7464737d7453d847ab0d06440da5ae7013654b8481483bb5ed'
def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==_LAYOUT_SHA,'Scoped qualification layout mismatch'
 # Use the v17 measured finish and its own v11 module. Bypass only the
 # layout010-specific v15 pickup wrapper, retaining default local IK.
 helix=adaptive.helix;original=helix._integrated_finish
 helix._integrated_finish=adaptive._hex_face_finish
 c.report['measured_hex_recovery_v21']={'layout_sha256':_LAYOUT_SHA,'finish_implementation':'adaptive_hex_helix_strategy_v17.py','base_implementation':'integrated_helix_strategy_v11.py','layout010_pregrasp_overrides':False,'physical_parameters_changed':False,'whole_episode_frame_cap':2400,'source_depth_min_m':.008,'internal_finish_depth_m':.0083}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=original
