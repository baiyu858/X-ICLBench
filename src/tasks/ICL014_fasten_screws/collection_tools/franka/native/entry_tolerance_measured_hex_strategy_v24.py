"""One causal recovery: source016 nut1 entry tolerance aligned to default IK."""
from pathlib import Path
import hotload
adaptive=hotload.load('entry_hex_reference_v24',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
entry=hotload.load('scoped_entry_continuation_v24',Path(__file__).resolve().parent/'scoped_entry_continuation_v24.py')
_LAYOUT='fcfd6b99034a51d0a1eb8212c7d996d87abef05d1d1f592d8db2ab505a2fe7f5'
def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==_LAYOUT
 helix=adaptive.helix;old_finish=helix._integrated_finish;old_continuation=helix.continuation
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=entry
 c.report['scoped_entry_recovery_v24']={'layout':_LAYOUT,'phase':'nut1_thread_entry','position_tolerance_m':.003,'rotation_tolerance_rad':.025,'joint_excursion_limit_rad':.65,'other_phases_unchanged':True,'final_contract_unchanged':True,'physics_parameters_changed':False}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=old_finish;helix.continuation=old_continuation
