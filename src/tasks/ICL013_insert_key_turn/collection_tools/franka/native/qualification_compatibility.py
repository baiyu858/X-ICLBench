"""Narrow audited proof reuse for physically tested, failure-only side placement."""
import hashlib,json
from pathlib import Path

def verify_measured_side_descent(task,evidence,qualified):
 before_path=Path(evidence['before_path']);block_path=Path(evidence['block_path']);probe_path=Path(evidence['actual_recovery_probe'])
 for path in [before_path,block_path,probe_path]:assert path.is_relative_to(task/'reports') and path.is_file()
 before=before_path.read_text();block=block_path.read_text();current=(task/'code/key_control.py').read_text();assert current.count(block)==1 and block.startswith(' def lower_side_lock_to_support(self):\n')
 failure_before="     if not -.002<=gap<=.035:raise\n     self.report.setdefault('low_table_release_fallback',[]).append"
 failure_after="     if side_release and gap>.035:\n      self.lower_side_lock_to_support();actual,actual_rot=self.pose(label);gap=float((vertices@actual_rot.T+actual)[:,2].min()-top)\n     if not -.002<=gap<=.035:raise\n     self.report.setdefault('low_table_release_fallback',[]).append"
 assert current.count(failure_after)==1 and current.count('assert 1<=len(goals)<=16')==1
 inverse=current.replace(block,'').replace(failure_after,failure_before).replace('assert 1<=len(goals)<=16','assert 1<=len(goals)<=4')
 assert inverse==before and hashlib.sha256(before.encode()).hexdigest()==qualified['code_sha256']['key_control.py']
 assert hashlib.sha256(current.encode()).hexdigest()==evidence['new_sha256']
 assert hashlib.sha256((task/'code/side_presentation.py').read_bytes()).hexdigest()==qualified['code_sha256']['side_presentation.py']
 proof=json.loads(probe_path.read_text());assert proof['passed'] and proof['not_a_delivery'] and proof['cumulative_physics_duration_s']<=80
 descent=proof['measured_descent'][-1];assert descent['initial_gap_m']>.035 and -.002<=descent['final_gap_m']<=.035
 assert descent['steps'] and all(x['native_collision_checked'] and x['max_joint_step_rad']<=.050001 for x in descent['steps'])
 gates=json.loads((task/'configs/acceptance_policy.json').read_text())['added_numeric_gates']
 assert max(proof['home_errors_rad'].values())<=gates['home_joint_error_rad']
 for label in ['key','slot']:
  assert proof['final_stability'][label]['translation_m']<=gates['final_position_stability_m'] and proof['final_stability'][label]['angle_deg']<=gates['final_rotation_stability_deg']
 return dict(passed=True,nominal_passed_physical_path_unchanged=True,failure_only_descent_physically_passed=True)
