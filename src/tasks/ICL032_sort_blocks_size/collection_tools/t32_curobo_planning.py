from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse, json
from pathlib import Path
RX = (-0.28, 0.28)
RY = (-0.28, 0.2)
Z = 0.765

def plan(d):
    out = []
    for b in sorted(d['blocks'], key=lambda x: x['size_rank']):
        (sx, sy) = b['initial_xy']
        (tx, ty) = b['target_xy']
        if not (RX[0] <= sx <= RX[1] and RY[0] <= sy <= RY[1] and (RX[0] <= tx <= RX[1]) and (RY[0] <= ty <= RY[1])):
            raise ValueError(f"unreachable {b['name']}")
        half_height = (b.get('effective_extents_m') or [0, 0, 0.07 * b['scale'][2]])[2] / 2
        z = Z + half_height
        out.append({'block': b['name'], 'asset': b['asset'], 'planner': 'curobo_solve', 'phases': [{'name': n, 'pose_xyz': [x, y, zz]} for (n, x, y, zz) in [('approach', sx, sy, z + 0.1), ('grasp', sx, sy, z), ('lift', sx, sy, z + 0.12), ('transfer', tx, ty, z + 0.12), ('place', tx, ty, z), ('retreat', tx, ty, z + 0.1)]]})
    return {'task': d['task'], 'seed': d['seed'], 'planner_backend': 'shared_runtime.NativeCuroboBackend', 'routes': out}
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('layout')
    p.add_argument('--output')
    a = p.parse_args()
    s = json.dumps(plan(_public_loads(Path(a.layout).read_text())), indent=2) + '\n'
    Path(a.output).write_text(s) if a.output else print(s)
