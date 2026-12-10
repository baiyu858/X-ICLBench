"""Shared Hard clutter acceptance. Missing evidence is a failure, never a fallback."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict, dataclass
import math
POLICY = 'hard_clutter_source_fidelity_physical_visibility_v1'

@dataclass(frozen=True)
class QualityLimits:
    min_count: int = 9
    max_count: int = 18
    min_table_coverage: float = 0.12
    min_object_pixels: int = 40
    min_occupied_grid_cells: int = 6
    contact_tolerance_m: float = 0.0001

def assess_rendered_layout(record, *, limits=QualityLimits()):
    issues = []

    def finite(v):
        return isinstance(v, (int, float)) and math.isfinite(v)
    if record.get('measurement') not in ('actual_rendered_semantic_masks', 'actual_rendered_instance_masks'):
        issues.append('actual_rendered_masks_required')
    count = record.get('object_count', 0)
    pixels = record.get('visible_pixels_per_object', {})
    if not limits.min_count <= count <= limits.max_count:
        issues.append('clutter_count_outside_reviewed_limits')
    if len(pixels) != count or any((not finite(n) or n < limits.min_object_pixels for n in pixels.values())):
        issues.append('missing_occluded_or_tiny_clutter')
    coverage = record.get('clutter_coverage_of_table')
    if not finite(coverage) or not limits.min_table_coverage <= coverage <= 1.0:
        issues.append('insufficient_visible_clutter_coverage')
    cells = record.get('occupied_grid_cells', 0)
    if not isinstance(cells, int) or cells < limits.min_occupied_grid_cells:
        issues.append('clutter_distribution_too_concentrated')
    contacts = record.get('mesh_table_contacts', [])
    if len(contacts) != count or any((not finite(r.get('minimum_mesh_above_table_m')) or abs(r['minimum_mesh_above_table_m']) > limits.contact_tolerance_m for r in contacts)):
        issues.append('floating_or_interpenetrating_clutter')
    if record.get('geometry', {}).get('passed') is not True:
        issues.append('pair_clearance_unverified')
    if record.get('robot_geometry', {}).get('passed') is not True:
        issues.append('robot_clearance_unverified')
    return dict(policy=POLICY, passed=not issues, issues=issues, limits=asdict(limits), material_and_asset_certificates_required_separately=True, task_motion_success_claimed=False)

def require_asset_quality(certificate, *, current_sha256, require_real_render=True):
    issues = []
    if certificate.get('sha256') != current_sha256:
        issues.append('asset_hash_changed')
    if certificate.get('source_shader_graphs_preserved') is not True:
        issues.append('source_material_fidelity_unverified')
    if certificate.get('static_support_passed') is not True:
        issues.append('stable_rest_pose_unverified')
    if require_real_render and certificate.get('real_render_approved') is not True:
        issues.append('real_render_unreviewed')
    if issues:
        raise ValueError('Hard asset rejected: ' + ', '.join(issues))
    return True
