"""Launch the ICL020_press_button_sequence Franka expert collector."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parents[4]
sys.path[:0] = [
    str(HERE),
    str(SOURCE_ROOT),
    str(SOURCE_ROOT / 'core/common/franka'),
]

from tasks.ICL020_press_button_sequence.collection_tools.franka.collector import ButtonSequenceCollector


def main(argv=None):
    return ButtonSequenceCollector.cli(HERE, argv, resident_state=globals())


if __name__ == '__main__':
    raise SystemExit(main())
