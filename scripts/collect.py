#!/usr/bin/env python3
"""Run an X-ICLBench collector without requiring an editable install."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from collection_pipeline.launcher import main

if __name__ == '__main__':
    raise SystemExit(main())
