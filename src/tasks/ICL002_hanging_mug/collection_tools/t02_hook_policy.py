"""Highest rack tier, classified in rack coordinates before world rotation."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
TOP_TIER_HEIGHT_TOLERANCE_M = 0.01
CONTRACT_VERSION = 't02_single_mug_highest_tier_v3'

def highest_tier_indices(geometry):
    hooks = geometry['rack']['hooks']
    if not hooks:
        raise ValueError('Rack has no hooks')
    top = max((float(h['frame'][2]) for h in hooks))
    return {h['index'] for h in hooks if top - float(h['frame'][2]) <= TOP_TIER_HEIGHT_TOLERANCE_M + 1e-09}
