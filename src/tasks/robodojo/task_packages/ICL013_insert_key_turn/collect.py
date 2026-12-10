"""Collect fresh episodes for this task."""
from pathlib import Path
import sys
ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'src/xiclbench').is_dir()))
sys.path.insert(0, str(ROOT / 'src'))
from xiclbench.collection import main
if __name__ == '__main__':
    raise SystemExit(main(task=Path(__file__).resolve().parent.name))
