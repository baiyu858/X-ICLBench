"""Single T05 native Isaac expert episode."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import sys
import faulthandler
import signal
faulthandler.enable()
faulthandler.register(signal.SIGUSR1, all_threads=False)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tasks.ICL005_beat_block_hammer.collection_tools.expert.collector import main
if __name__ == '__main__':
    raise SystemExit(main())
