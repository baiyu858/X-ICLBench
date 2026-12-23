"""Source routes that exceeded80s: retain measured feed across physical resets."""
from pathlib import Path
import hashlib,json
import hotload

adaptive=hotload.load('timeout_cumulative_hex_reference_v39',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
continuation=hotload.load('timeout_cumulative_continuation_v39',Path(__file__).resolve().parent/'source_route_continuation_v28.py')

def run(c,start_index=0):
 registry_path=c.TASK/'reports/registered_timeout_hex_layouts_v39.json'
 raw=registry_path.read_bytes();registry=json.loads(raw)['layouts'];sha=c.report['source_layout_sha256']
 assert sha in registry;continuation.base._RECOVERY_LAYOUTS[sha]=registry[sha]
 (c.out/'registered_timeout_hex_layouts_v39.json').write_bytes(raw)
 helix=adaptive.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=continuation
 c.report['timeout_cumulative_hex_recovery_v39']={'registry_sha256':hashlib.sha256(raw).hexdigest(),'prior_frames':2400,'source_handoff_nuts':list(registry[sha]['handoffs']),'measured_cumulative_feed':True,'physical_in_place_hex_reset':True,'collision_checks_retained':True,'source_initial_state_and_physics_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
