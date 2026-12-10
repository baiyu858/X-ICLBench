"""Resolve packaged USDs explicitly; upstream category lookup ignores overrides."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
TABLE_COLOR_RGB = CLEAN_TABLE_COLOR_RGB

def load_layout(episode_id, split='clean'):
    if split not in ('clean', 'hard'):
        raise ValueError("split must be 'clean' or 'hard'")
    if isinstance(episode_id, bool) or not isinstance(episode_id, int) or episode_id < 0:
        raise ValueError('episode_id must be a nonnegative integer')
    from core.common.seeded_scene import perturb_xy
    layout = _public_loads((ROOT / 'configs/task_scene.json').read_text())
    perturb_xy(layout, episode_id, ('t', 'target_t'), radius=0.015)
    overrides = {}
    for kind in ('Rigid', 'Geometry'):
        for group in layout[kind].values():
            for item in group:
                if 'asset_override' not in item:
                    continue
                path = (ROOT / item['asset_override']).resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                overrides[item['label']] = str(path)
    return (layout, overrides, TABLE_COLOR_RGB)
