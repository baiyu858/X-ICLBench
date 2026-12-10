"""T15 single-pen A-cup entry point: shared Clean/Hard scenes and cuRobo."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import os
from pathlib import Path
import sys
from t15_official_expert import Episode, main as worker_main
from t15_process import COMPLETION_ENV, supervise

def main():
    if os.environ.get(COMPLETION_ENV):
        return worker_main()
    return supervise([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
if __name__ == '__main__':
    raise SystemExit(main())
