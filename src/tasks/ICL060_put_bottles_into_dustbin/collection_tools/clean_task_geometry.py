"""Pin bottle/bin sizes to the actual 75 successful Clean episodes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / 'assets/clean_task_metric_reference.json'

def check_layout(layout):
    reference = _public_loads(POLICY_PATH.read_text())
    objects = {o['label']: o for o in [*layout['Rigid']['bottle'], *layout['Geometry']['dustbin']]}
    if set(objects) != {'bottle0', 'bottle1', 'dustbin'}:
        raise ValueError('Clean metric size mismatch: wrong task object set')
    fitted = {o['name']: o for o in layout['ReferenceClutter']['task_objects']}
    for (label, obj) in objects.items():
        expected = np.asarray(reference['scale_xyz'][label])
        if not np.allclose(obj['scale'], expected, rtol=0, atol=1e-09) or not np.allclose(fitted[label]['scale_xyz'], expected, rtol=0, atol=1e-09):
            raise ValueError('Clean metric size mismatch: ' + label + ' expected ' + str(expected.tolist()) + '; image fitting cannot resize task assets')
        if fitted[label]['asset_sha256'] != reference['task_asset_sha256'][label]:
            raise ValueError('Clean metric asset mismatch: ' + label)
    return dict(passed=True, policy=reference['version'], reference_episode_count=reference['reference_episode_count'], scales=reference['scale_xyz'], nominal_dimensions_m=reference['nominal_dimensions_m'])

def audit_native(ep):
    from pxr import Usd, UsdGeom
    reference = _public_loads(POLICY_PATH.read_text())
    objects = {**ep.native_objects, 'dustbin': ep.bin_obj}
    actual = {}
    for (label, obj) in objects.items():
        matrix = np.asarray(UsdGeom.Xformable(ep.stage.GetPrimAtPath(obj.prim_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        scale = np.linalg.norm(matrix[:3, :3], axis=1)
        if not np.allclose(scale, reference['scale_xyz'][label], rtol=0, atol=1e-06):
            raise RuntimeError('Clean native instance scale mismatch: ' + label + ' ' + str(scale.tolist()))
        actual[label] = scale.tolist()
    return dict(passed=True, policy=reference['version'], source='actual_composed_native_USD_instance_transforms', actual_scale_xyz=actual, nominal_dimensions_m=reference['nominal_dimensions_m'])
