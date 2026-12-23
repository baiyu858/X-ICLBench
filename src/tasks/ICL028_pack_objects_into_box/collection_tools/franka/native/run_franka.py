"""Launch the ICL028_pack_objects_into_box Franka expert collector."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parents[4]
sys.path[:0] = [
    str(HERE),
    str(SOURCE_ROOT),
    str(SOURCE_ROOT / 'core/common/franka'),
]

from tasks.ICL028_pack_objects_into_box.collection_tools.franka.collector import PackingCollector


def main(argv=None):
    return PackingCollector.cli(HERE, argv, resident_state=globals())


if __name__ == '__main__':
    raise SystemExit(main())
