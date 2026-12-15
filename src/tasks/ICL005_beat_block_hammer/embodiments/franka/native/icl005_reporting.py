"""JSON support for native planner diagnostics and OmegaConf configurations."""
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf


def json_default(value):
    # OmegaConf must be checked before attribute-based tensor/array handling.
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, 'detach') and hasattr(value, 'cpu'):
        return value.detach().cpu().tolist()
    raise TypeError(f'Unsupported JSON diagnostic type: {type(value).__name__}')
