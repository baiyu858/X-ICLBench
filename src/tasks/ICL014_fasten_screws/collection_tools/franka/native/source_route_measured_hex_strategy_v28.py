"""clean049: retain the native IK envelope and stage source nut2 before pickup."""
from pathlib import Path
import hotload

adaptive=hotload.load('source_route_hex_reference_v28',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
continuation=hotload.load('source_route_continuation_v28',Path(__file__).resolve().parent/'source_route_continuation_v28.py')
LAYOUT='e1df91f26931e199f05d15f48c7b1fff181bbf21b10d2f8dd46eeac85fe7c683'

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==LAYOUT
 helix=adaptive.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=continuation
 c.report['native_ik_envelope_source_handoff_v28']={'position_tolerance_m':.003,'rotation_tolerance_rad':.025,'joint_excursion_limit_rad':.650001,'collision_checks_retained':True,'source_layout_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
