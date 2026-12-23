"""Collect one delivered Franka sample."""
from pathlib import Path
from tasks.ICL012_insert_tubes.collection_tools.franka.collector import TubeCollector

if __name__ == '__main__':
    raise SystemExit(TubeCollector.cli(Path(__file__).resolve().parent))
