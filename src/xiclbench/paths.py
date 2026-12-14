"""Resolve public task paths from environment variables."""
import os
from pathlib import Path

def expand_path(value):
    return os.path.expandvars(os.path.expanduser(str(value)))
