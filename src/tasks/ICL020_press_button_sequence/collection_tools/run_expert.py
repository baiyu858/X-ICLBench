"""Standard single-episode expert entry for ICL020_press_button_sequence."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tasks.ICL020_press_button_sequence.collection_tools.expert.collector import main
if __name__ == '__main__':
    raise SystemExit(main())
