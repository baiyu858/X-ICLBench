from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import json
import os
import random
from pathlib import Path
X = (-0.2, 0.2)
Y = (-0.22, -0.04)
TX = (-0.24, -0.12, 0, 0.12, 0.24)
TY = 0.12
S = (0.85, 1.15, 1.3, 1.5, 1.85)
C = ((0.92, 0.18, 0.22), (0.18, 0.55, 0.95), (0.98, 0.78, 0.12), (0.22, 0.78, 0.36), (0.7, 0.28, 0.86))
ASSET_INDICES = (5, 8, 6, 9, 7)

def _asset_root():
    override = os.environ.get('ROBODOJO_ASSET_ROOT')
    candidates = [Path(override).expanduser() if override else None, Path(_public_path('${ROBODOJO_ASSET_ROOT}'))]
    for root in candidates:
        if root and (root / 'Object/RoboDojo/Rigid/block').is_dir():
            return root
    raise FileNotFoundError('RoboDojo asset cache is unavailable')

def _metadata(index):
    folder = _asset_root() / 'Object/RoboDojo/Rigid/block' / f'{index:05d}'
    usd = folder / 'object.usdz'
    meta = folder / 'metadata.json'
    if not usd.is_file() or not meta.is_file():
        raise FileNotFoundError(f'missing block asset: {folder}')
    data = _public_loads(meta.read_text())
    vertices = data.get('geometry', {}).get('aligned_bbox', {}).get('vertices', [])
    if not vertices:
        raise ValueError(f'block asset has no aligned bbox: {folder}')
    ext = [max((v[j] for v in vertices)) - min((v[j] for v in vertices)) for j in range(3)]
    return {'usd': str(usd), 'base_extents_m': [round(v, 6) for v in ext]}

def sample(seed):
    r = random.Random(seed)
    xs = list(TX)
    r.shuffle(xs)
    blocks = []
    for (i, (x, y, s, index)) in enumerate(zip(xs, [r.uniform(*Y) for _ in xs], S, ASSET_INDICES)):
        info = _metadata(index)
        blocks.append({'name': f'block_{i}', 'asset': f'block/{index:05d}', 'asset_usd': info['usd'], 'scale': [s] * 3, 'base_extents_m': info['base_extents_m'], 'effective_extents_m': [round(v * s, 6) for v in info['base_extents_m']], 'color': list(C[i]), 'initial_xy': [round(x, 4), round(y, 4)], 'target_xy': [TX[i], TY], 'size_rank': i, 'target_slot': i})
    return {'task': 'ICL032_sort_blocks_size', 'seed': seed, 'asset_root': str(_asset_root()), 'reachability_envelope': {'x': [-0.28, 0.28], 'y': [-0.28, 0.2]}, 'blocks': blocks, 'goal': {'order': 'ascending_size', 'target_row_y': TY, 'target_x': list(TX)}}
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=3200)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    data = sample(a.seed)
    text = json.dumps(data, indent=2) + '\n'
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text)
    else:
        print(text)
