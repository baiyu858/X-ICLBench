"""Select the existing Clean controller independently of scene loading."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def select_execution_policy(metadata, policy):
    if policy not in ('auto', 'clean'):
        raise ValueError('Unsupported T02 execution policy: ' + str(policy))
    if policy == 'clean':
        source = metadata.pop('hard_layout_file', None)
        if source is not None:
            metadata['source_hard_layout_file'] = source
        metadata['execution_policy'] = 'clean'
    return metadata

def has_hard_scene(metadata):
    """Scene geometry survives choosing the shared Clean execution policy."""
    return bool(metadata.get('hard_layout_file') or metadata.get('source_hard_layout_file') or metadata.get('generated_hard'))
