"""Corrected scene-isolation recollection: adaptive measured hex seating without layout010 pregrasp overrides."""
from pathlib import Path
import hotload
adaptive=hotload.load('legacy_hex_reference_v23',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
_LAYOUT_SHAS=('9beed918e61e83db0ead81e11beaf77c9f575c9ff7dc9644ba821bfbe21d0152','ddc90e151d4a4b5ef735a3bb014ffb3640a264b4e98a0133b8e3bd0c06315e97')
def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')in _LAYOUT_SHAS,'Scoped qualification layout mismatch'
 # Use the v17 measured finish and its own v11 module. Bypass only the
 # layout010-specific v15 pickup wrapper, retaining default local IK.
 helix=adaptive.helix;original=helix._integrated_finish
 helix._integrated_finish=adaptive._hex_face_finish
 c.report['legacy_isolated_measured_hex_v23']={'layout_sha256':c.report['source_layout_sha256'],'finish_implementation':'adaptive_hex_helix_strategy_v17.py','base_implementation':'integrated_helix_strategy_v11.py','layout010_pregrasp_overrides':False,'physical_parameters_changed':False,'whole_episode_frame_cap':2400,'source_depth_min_m':.008,'internal_finish_depth_m':.0083}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=original
