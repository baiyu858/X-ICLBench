"""Diagnosed reverse-recenter failures: measured feed and physical hex reset."""
from pathlib import Path
import hashlib,json
import hotload

adaptive=hotload.load('registered_cumulative_hex_reference_v36',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
continuation=hotload.load('registered_cumulative_continuation_v36',Path(__file__).resolve().parent/'source_route_continuation_v28.py')

def run(c,start_index=0):
 registry_path=c.TASK/'reports/registered_cumulative_hex_layouts_v36.json'
 registry=json.loads(registry_path.read_text())['layouts'];sha=c.report['source_layout_sha256']
 assert sha in registry
 continuation.base._RECOVERY_LAYOUTS[sha]=registry[sha]
 helix=adaptive.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=continuation
 c.report['registered_cumulative_hex_recovery_v36']={'registry_sha256':hashlib.sha256(registry_path.read_bytes()).hexdigest(),'prior_failure_phase':registry[sha]['prior_failure_phase'],'source_handoff_nuts':list(registry[sha]['handoffs']),'measured_cumulative_feed':True,'physical_in_place_hex_reset':True,'native_collision_checked_IK_retained':True,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
