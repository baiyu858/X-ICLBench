"""One approved asset geometry per physical piece, shared across all human layouts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json, numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]

def fixed_geometry(obj, table_z):
    manifest = _public_loads((ROOT / 'assets/manifest.json').read_text())
    by_path = {a['path']: a for a in manifest['assets']}
    asset = obj['asset']
    dimensions = np.asarray(by_path[asset]['dimensions_m'], float)
    r = Rotation.from_quat(np.roll(obj['orientation_wxyz'], -1)).as_matrix()
    position = np.asarray(obj['position_xyz_m']).copy()
    position[2] = table_z + float((np.abs(r) @ dimensions)[2]) / 2
    return (position, dimensions, [1.0, 1.0, 1.0])
