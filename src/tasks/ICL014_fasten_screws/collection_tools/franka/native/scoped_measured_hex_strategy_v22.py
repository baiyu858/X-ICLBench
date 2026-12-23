"""Scoped depth-only recovery rollout: adaptive measured hex seating without layout010 pregrasp overrides."""
from pathlib import Path
import hotload
adaptive=hotload.load('general_hex_reference_v22',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
_LAYOUT_SHAS=('a5f5ef0b41c17836a0955635c73b3523e77a62d097c6df30a2b004b53a5e51fd', '0101a04d206018abd3cb7351070dd6094a925680906a18c31829f13333a1d0a0', 'fcfd6b99034a51d0a1eb8212c7d996d87abef05d1d1f592d8db2ab505a2fe7f5', '3b889efa679ead54246a61fc22483709858da3c8eb300d96ae44f419dfc89bc5', '3d97b09ae2bbb74c6b1b65a7b34ec92da51c206ae9158b276f35dcd20b4f8694', '91b63db059f93c12820ec98ca674856adf7f31c93d5056623d3329d1cca29f18', 'e1df91f26931e199f05d15f48c7b1fff181bbf21b10d2f8dd46eeac85fe7c683')
def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')in _LAYOUT_SHAS,'Scoped qualification layout mismatch'
 # Use the v17 measured finish and its own v11 module. Bypass only the
 # layout010-specific v15 pickup wrapper, retaining default local IK.
 helix=adaptive.helix;original=helix._integrated_finish
 helix._integrated_finish=adaptive._hex_face_finish
 c.report['measured_hex_recovery_v22']={'layout_sha256':c.report['source_layout_sha256'],'finish_implementation':'adaptive_hex_helix_strategy_v17.py','base_implementation':'integrated_helix_strategy_v11.py','layout010_pregrasp_overrides':False,'physical_parameters_changed':False,'whole_episode_frame_cap':2400,'source_depth_min_m':.008,'internal_finish_depth_m':.0083}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=original
