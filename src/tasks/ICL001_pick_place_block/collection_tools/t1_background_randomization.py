"""Reuse T12's appearance sampler and material builder for T01 episodes."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
import importlib.util
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def shared_randomization():
    path = _PublicPath(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/background_randomization.py'))
    spec = importlib.util.spec_from_file_location('t01_shared_shared_randomization', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_background_config(path=None):
    module = shared_randomization()
    supplied = _public_loads(Path(path or ROOT / 'randomization.json').read_text())
    from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
    fixed_color = list(CLEAN_TABLE_COLOR_RGB)
    configured_color = supplied.get('tablecloth', {}).get('fixed_color_rgb')
    if configured_color is not None and [float(channel) for channel in configured_color] != fixed_color:
        raise ValueError('T01 Clean table color must match shared_runtime/official_environment.py:CLEAN_TABLE_COLOR_RGB')
    config = {'positions': {'enabled': False}, 'layout': {'enabled': False}, 'object_colors': {'enabled': False}, 'tablecloth': {'enabled': True, 'patterns': ['khaki']}, 'fixed_clean_table_color_rgb': fixed_color}
    for section in ('positions', 'layout', 'object_colors'):
        config[section]['enabled'] = False
    if supplied.get('object_colors', {}).get('enabled', False):
        raise ValueError('T01 keeps the red cube and green plate colors fixed')
    cloth = config['tablecloth']
    if set(cloth) != {'enabled', 'patterns'} or type(cloth['enabled']) is not bool:
        raise ValueError('Invalid tablecloth randomization configuration')
    if not isinstance(cloth['patterns'], list) or not cloth['patterns'] or any((p not in module.BACKGROUND_COLORS for p in cloth['patterns'])):
        raise ValueError('tablecloth patterns must be white, black, khaki or wood')
    return config

def prepare_background(seed, config, output_dir):
    """Record the fixed native table color; do not add a backdrop or divider."""
    module = shared_randomization()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    appearance = module.sample_appearance(seed, config)
    appearance['tablecloth']['color'] = list(config['fixed_clean_table_color_rgb'])
    appearance['tablecloth']['pattern'] = 'fixed_clean_table_color'
    appearance.pop('object_colors', None)
    appearance['clean_table_color_policy'] = 'sharedruntime_clean_fixed_v1'
    appearance['clean_table_color_rgb'] = list(config['fixed_clean_table_color_rgb'])
    appearance['source'] = 'shared_runtime/official_environment.py:CLEAN_TABLE_COLOR_RGB'
    appearance['scope'] = 'RoboDojo native official scene; native Table visual material only'
    appearance['overlay'] = None
    (output_dir / 'randomization.json').write_text(json.dumps(appearance, indent=2) + '\n')
    return (None, appearance)
