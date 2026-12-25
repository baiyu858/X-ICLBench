"""clean066: keep the source handoff and use measured cumulative thread feed."""
from pathlib import Path
import hotload

adaptive=hotload.load('source_route_hex_reference_v29',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
continuation=hotload.load('source_route_continuation_v28',Path(__file__).resolve().parent/'source_route_continuation_v28.py')
LAYOUT='d1a5fb4f5a39e7b24fb001f92f1a74e962ef94b0ebaa6ed516b5f46b456ce8e1'

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256')==LAYOUT
 helix=adaptive.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=continuation
 c.report['measured_feed_source_handoff_v29']={'position_tolerance_m':.003,'rotation_tolerance_rad':.025,'joint_excursion_limit_rad':.650001,'collision_checks_retained':True,'source_layout_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
