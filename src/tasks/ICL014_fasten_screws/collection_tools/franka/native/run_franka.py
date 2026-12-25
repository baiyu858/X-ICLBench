"""Collect one delivered Franka sample."""
from pathlib import Path
from tasks.ICL014_fasten_screws.collection_tools.franka.collector import ScrewCollector

if __name__ == '__main__':
    raise SystemExit(ScrewCollector.cli(Path(__file__).resolve().parent))
