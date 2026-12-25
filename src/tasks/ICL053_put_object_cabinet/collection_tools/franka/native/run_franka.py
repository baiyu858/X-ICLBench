"""Collect one delivered Franka sample."""
from pathlib import Path
from tasks.ICL053_put_object_cabinet.collection_tools.franka.collector import CabinetCollector

if __name__ == '__main__':
    raise SystemExit(CabinetCollector.cli(Path(__file__).resolve().parent))
