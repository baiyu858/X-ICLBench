"""Run T14 on the official RoboDojo task scene with shared cameras and cuRobo."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from t14_official_expert import main
if __name__ == '__main__':
    raise SystemExit(main())
