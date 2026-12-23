"""Collect one delivered Franka sample."""
from pathlib import Path
from tasks.ICL030_classify_objects_bins.collection_tools.franka.collector import BinCollector

if __name__ == '__main__':
    raise SystemExit(BinCollector.cli(Path(__file__).resolve().parent))
