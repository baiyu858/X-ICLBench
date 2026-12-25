"""Scoped recovery: cumulative feed and in-place hex reset avoid failed reverse recenter."""
from pathlib import Path
import hotload

adaptive=hotload.load('ratchet_recenter_reference_v30',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
continuation=hotload.load('native_envelope_continuation_v25',Path(__file__).resolve().parent/'native_envelope_continuation_v25.py')
LAYOUTS=('cdf52832d450607217f66c438018623ee43d35fb9b42e74fa154adca8e9e8a45', '29c43f47e4b5fe90b00bc14c8d1526ece29556c3b9b66f99b25d3cddf9088ca2')

def run(c,start_index=0):
 assert c.report.get('source_layout_sha256') in LAYOUTS
 helix=adaptive.helix;prior_finish=helix._integrated_finish;prior_continuation=helix.continuation
 helix._integrated_finish=adaptive._hex_face_finish;helix.continuation=continuation
 c.report['ratchet_recenter_recovery_v30']={'position_tolerance_m':.003,'rotation_tolerance_rad':.025,'joint_excursion_limit_rad':.650001,'collision_checks_retained':True,'source_layout_unchanged':True,'final_contract_unchanged':True,'maximum_causal_attempts':1}
 try:return helix.run(c,start_index=start_index)
 finally:helix._integrated_finish=prior_finish;helix.continuation=prior_continuation
